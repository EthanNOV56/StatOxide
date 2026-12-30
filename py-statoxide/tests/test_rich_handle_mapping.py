"""Frozen Rich Handle + Read-Only Mapping protocol tests (`PyReadonlyMapping`)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

import statoxide as so


def _assert_value_equal(got: object, expected: object) -> None:
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(got, expected)
    elif isinstance(expected, Mapping):
        assert isinstance(got, Mapping)
        assert list(got.keys()) == list(expected.keys())
        for k, v in expected.items():
            _assert_value_equal(got[k], v)
    elif isinstance(expected, list):
        assert isinstance(got, list) and len(got) == len(expected)
        for g_item, e_item in zip(got, expected, strict=True):
            _assert_value_equal(g_item, e_item)
    elif isinstance(expected, float) and np.isnan(expected):
        assert isinstance(got, float) and np.isnan(got)
    elif type(expected).__module__.startswith("statoxide"):
        assert type(got) is type(expected)
        assert repr(got) == repr(expected)
    else:
        assert got == expected


def _assert_readonly_mapping_contract(handle: object) -> None:
    """Verify exact Python read-only `Mapping` semantics and 1:1 `to_dict()` parity."""
    plain = handle.to_dict()  # type: ignore[attr-defined]
    assert isinstance(plain, dict)
    assert len(plain) > 0

    assert len(handle) == len(plain)  # type: ignore[arg-type]
    assert list(handle) == list(plain.keys())  # type: ignore[call-overload]
    assert handle.keys() == list(plain.keys())  # type: ignore[attr-defined]
    assert len(handle.values()) == len(plain)  # type: ignore[attr-defined]
    assert [k for k, _ in handle.items()] == list(plain.keys())  # type: ignore[attr-defined]

    # `dict(handle)` and `{**handle}` unpack identically to `to_dict()`
    from_dict = dict(handle)  # type: ignore[call-overload]
    from_unpack = {**handle}  # type: ignore[dict-item]
    assert list(from_dict.keys()) == list(plain.keys())
    assert list(from_unpack.keys()) == list(plain.keys())

    for key, expected in plain.items():
        assert key in handle  # type: ignore[operator]
        got = handle[key]  # type: ignore[index]
        got_via_get = handle.get(key)  # type: ignore[attr-defined]
        _assert_value_equal(got, expected)
        _assert_value_equal(got_via_get, expected)
        _assert_value_equal(from_dict[key], expected)
        _assert_value_equal(from_unpack[key], expected)

    # Missing hashable keys
    assert "__definitely_missing__" not in handle  # type: ignore[operator]
    assert 0 not in handle  # type: ignore[operator]
    assert handle.get("__definitely_missing__") is None  # type: ignore[attr-defined]
    assert handle.get("__definitely_missing__", 42) == 42  # type: ignore[attr-defined]
    assert handle.get(0, "fallback") == "fallback"  # type: ignore[attr-defined]

    with pytest.raises(KeyError) as exc_missing:
        _ = handle["__definitely_missing__"]  # type: ignore[index]
    assert exc_missing.value.args == ("__definitely_missing__",)

    with pytest.raises(KeyError) as exc_tuple:
        _ = handle[("a", "b")]  # type: ignore[index]
    assert exc_tuple.value.args == (("a", "b"),)

    with pytest.raises(KeyError) as exc_int:
        _ = handle[0]  # type: ignore[index]
    assert exc_int.value.args == (0,)

    # Unhashable keys raise TypeError (matching Python dict)
    with pytest.raises(TypeError):
        _ = handle[[]]  # type: ignore[index]
    with pytest.raises(TypeError):
        _ = [] in handle  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = handle.get([], 1)  # type: ignore[attr-defined]

    # Frozen immutability: item mutation, item deletion, and attribute assignment all fail
    first_key = next(iter(plain.keys()))
    with pytest.raises(TypeError):
        handle[first_key] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        del handle[first_key]  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        handle._new_attr = 123  # type: ignore[attr-defined]

    # Match-statement mapping pattern (Py_TPFLAGS_MAPPING)
    matched = False
    match handle:
        case {**rest}:
            assert len(rest) == len(plain)
            matched = True
    assert matched
    assert isinstance(handle, Mapping)
    assert not isinstance(handle, dict)


def test_existing_rich_handles_readonly_mapping() -> None:
    """Verify LinearResult, GlmResult, FeOlsResult, IvResult, CoxPhResult, and AftResult."""
    rng = np.random.default_rng(202609)
    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x = np.column_stack([np.ones(n), x1, x2])
    y = 1.0 + 2.0 * x1 - 0.5 * x2 + rng.normal(scale=0.5, size=n)

    # 1. LinearResult
    ols_res = so.reg.fit_ols(x, y)
    _assert_readonly_mapping_contract(ols_res)

    # 2. GlmResult
    y_pois = rng.poisson(np.exp(0.2 + 0.3 * x1)).astype(np.float64)
    glm_res = so.reg.fit_glm(x, y_pois, family="poisson")
    _assert_readonly_mapping_contract(glm_res)

    # 3. FeOlsResult
    fe_group = np.repeat(np.arange(10, dtype=np.int64), n // 10)
    fe_res = so.panel.fit_fe_ols(y, np.column_stack([x1, x2]), [fe_group])
    _assert_readonly_mapping_contract(fe_res)

    # 4. IvResult
    z = rng.normal(size=n)
    endog = 0.8 * z + 0.4 * x1 + rng.normal(scale=0.5, size=n)
    y_iv = 1.0 + 1.5 * endog - 0.3 * x1 + rng.normal(scale=0.5, size=n)
    iv_res = so.panel.fit_iv(
        y_iv,
        endog[:, None],
        np.column_stack([np.ones(n), x1]),
        z[:, None],
    )
    _assert_readonly_mapping_contract(iv_res)

    # 5. CoxPhResult & 6. AftResult
    time = rng.exponential(scale=np.exp(0.5 - 0.4 * x1), size=n) + 0.05
    event = (rng.uniform(size=n) < 0.8).astype(np.float64)
    cox_res = so.survival.fit_cox_ph(time, event, np.column_stack([x1, x2]))
    _assert_readonly_mapping_contract(cox_res)

    aft_res = so.survival.fit_aft(time, event, np.column_stack([x1, x2]), family="weibull")
    _assert_readonly_mapping_contract(aft_res)


def test_track1_rich_handles_readonly_mapping() -> None:
    """Verify AutoInfer 2.0 and Wave A5 frozen rich handles implement read-only Mapping."""
    rng = np.random.default_rng(202610)
    n = 96
    unit = np.arange(n, dtype=np.int64)
    c1 = np.repeat(np.arange(12, dtype=np.int64), n // 12)
    c2 = np.tile(np.arange(8, dtype=np.int64), n // 8)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x = np.column_stack([np.ones(n), x1, x2])
    y = 0.5 + 1.2 * x1 - 0.8 * x2 + rng.normal(scale=0.5, size=n)

    samp = so.infer.sample_from_ids(unit, c1, second_cluster_ids=c2)
    ols_stage = samp.fit_ols_xy(x, y)
    ev = ols_stage.estimate_coefs()
    _assert_readonly_mapping_contract(ev)

    vcov_rep = ev.vcov_report("two_way_cluster")
    _assert_readonly_mapping_contract(vcov_rep)

    wald_res = ev.joint_wald("hc0")
    _assert_readonly_mapping_contract(wald_res)

    sim_res = ev.simultaneous_ci("hc0", n_draws=500, seed=42)
    _assert_readonly_mapping_contract(sim_res)

    comp = so.infer.compare_inference(ols_stage.estimate_coef(1), ["hc0", "cr0", "two_way_cluster"])
    _assert_readonly_mapping_contract(comp)

    # Wave A5 GBDT, Survival GBDT, and TreeSHAP result handles
    x_ml = np.column_stack([x1, x2, rng.normal(size=n)])
    reg = so.learners.fit_hist_gbdt_regressor(
        x_ml, y, n_estimators=8, max_depth=3, min_samples_leaf=5, seed=42
    )
    _assert_readonly_mapping_contract(reg)

    y_bin = (y > np.median(y)).astype(np.float64)
    clf = so.learners.fit_hist_gbdt_classifier(
        x_ml, y_bin, n_estimators=8, max_depth=3, min_samples_leaf=5, seed=42
    )
    _assert_readonly_mapping_contract(clf)

    times = np.exp(0.3 - 0.5 * x1) * rng.exponential(size=n) + 0.05
    events = (rng.uniform(size=n) < 0.8).astype(np.float64)
    surv = so.learners.fit_hist_gbdt_survival_cox(
        x_ml, times, events, n_estimators=8, max_depth=3, min_samples_leaf=5, seed=42
    )
    _assert_readonly_mapping_contract(surv)

    explainer = so.learners.TreeShapExplainer(reg, algorithm="linear")
    sv = explainer.shap_values(x_ml[:10])
    _assert_readonly_mapping_contract(sv)

    si = explainer.shap_interaction_values(x_ml[:5])
    _assert_readonly_mapping_contract(si)


def test_track2_survey_rich_handles_readonly_mapping() -> None:
    """Verify all 11 Wave B2 `statoxide.survey` frozen rich handles implement read-only Mapping."""
    rng = np.random.default_rng(202611)
    n = 48
    strata = np.repeat(np.arange(4, dtype=np.int64), 12)
    psu = np.repeat(np.arange(8, dtype=np.int64), 6)
    weights = rng.uniform(1.5, 4.0, size=n)
    x1 = rng.normal(size=n)
    x = np.column_stack([np.ones(n), x1])
    y = 2.0 + 1.3 * x1 + rng.normal(scale=0.5, size=n)
    denom = rng.uniform(1.0, 3.0, size=n)

    design = so.survey.SurveyDesign(n, psu=psu, strata=strata, weights=weights)
    _assert_readonly_mapping_contract(design)

    mean_res = so.survey.svy_mean(design, y, names=["y"])
    _assert_readonly_mapping_contract(mean_res)

    lin_res = design.infer_linearized(mean_res.estimates, mean_res.scores, names=["y"])
    _assert_readonly_mapping_contract(lin_res)

    rep_design = so.survey.ReplicateDesign.from_design(design, method="brr")
    _assert_readonly_mapping_contract(rep_design)

    rep_est = rep_design.svy_mean(y, names=["y"])
    _assert_readonly_mapping_contract(rep_est)

    q_res = so.survey.svy_quantile(design, y, [0.25, 0.5, 0.75])
    _assert_readonly_mapping_contract(q_res)

    glm_res = so.survey.svy_glm(design, x, y, family="gaussian", col_names=["intercept", "x1"])
    _assert_readonly_mapping_contract(glm_res)

    rs_res = glm_res.rao_scott_test(design, x, y, [1], method="working_wald")
    _assert_readonly_mapping_contract(rs_res)

    time = rng.exponential(scale=np.exp(0.3 - 0.4 * x1), size=n) + 0.1
    event = rng.uniform(size=n) < 0.75
    km_res = so.survey.svy_km(design, time, event, compute_se=True)
    _assert_readonly_mapping_contract(km_res)

    cox_res = so.survey.svy_coxph(design, x1[:, None], time, event, col_names=["x1"])
    _assert_readonly_mapping_contract(cox_res)

    m = 16
    x_fh = np.column_stack([np.ones(m), rng.normal(size=m)])
    d_fh = rng.uniform(0.2, 0.8, size=m)
    y_fh = x_fh @ np.array([1.0, 0.7]) + rng.normal(scale=np.sqrt(0.5 + d_fh))
    fh_res = so.survey.sae_fay_herriot(y_fh, x_fh, d_fh, method="reml")
    _assert_readonly_mapping_contract(fh_res)
    _ = so.survey.svy_ratio(design, y, denom, names=["r"])


def test_track2_wave_b1_gam_glmm_rich_handles_readonly_mapping() -> None:
    """Verify Wave B1 GamResult, BamResult, LmmResult, and GlmmResult implement read-only Mapping."""
    rng = np.random.default_rng(202612)
    n = 120
    x = rng.uniform(0.0, 2.0 * np.pi, size=n)
    y = np.sin(x) + rng.normal(scale=0.25, size=n)

    gam_res = so.reg.fit_gam(
        x[:, None],
        y,
        smooth_terms=[{"basis": "tp", "cols": [0], "k": 8, "label": "tp(x)"}],
        method="reml",
    )
    _assert_readonly_mapping_contract(gam_res)

    bam_res = so.reg.fit_bam(
        x[:, None],
        y,
        smooth_terms=[{"basis": "tp", "cols": [0], "k": 8, "label": "tp(x)"}],
        method="reml",
        discrete=True,
        n_discrete_bins=40,
    )
    _assert_readonly_mapping_contract(bam_res)

    groups = np.repeat(np.arange(12, dtype=np.int64), 10)
    x_fe = np.column_stack([np.ones(n), rng.normal(size=n)])
    z_re = np.column_stack([np.ones(n), rng.normal(size=n)])
    b_re = rng.normal(scale=[0.6, 0.3], size=(12, 2))
    y_lmm = x_fe @ np.array([1.0, 0.8]) + np.sum(z_re * b_re[groups], axis=1) + rng.normal(scale=0.5, size=n)
    lmm_res = so.reg.fit_lmm(x_fe, y_lmm, z_re, groups, reml=True, cov_structure="diagonal")
    _assert_readonly_mapping_contract(lmm_res)

    eta_g = x_fe @ np.array([-0.2, 0.7]) + b_re[groups, 0]
    y_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta_g))).astype(np.float64)
    glmm_res = so.reg.fit_glmm(x_fe, y_bin, groups, family="binomial", n_agq=1)
    _assert_readonly_mapping_contract(glmm_res)


def test_track2_wave_b3_tsa_conformal_rich_handles_readonly_mapping() -> None:
    """Verify all 24 Wave B3 `tsa` and `stats` conformal handles implement read-only Mapping."""
    rng = np.random.default_rng(202613)

    # 1. Intermittent / AutoCES / TBATS / ForecastPanel
    y_int = np.array(
        [0.0, 0.0, 4.0, 0.0, 3.0, 0.0, 0.0, 5.0, 0.0, 2.0, 0.0, 4.0, 0.0, 0.0, 3.0, 0.0],
        dtype=np.float64,
    )
    _assert_readonly_mapping_contract(so.tsa.fit_croston_classic(y_int))
    _assert_readonly_mapping_contract(so.tsa.fit_croston_sba(y_int))
    _assert_readonly_mapping_contract(so.tsa.fit_tsb(y_int))
    _assert_readonly_mapping_contract(so.tsa.fit_adida(y_int))
    _assert_readonly_mapping_contract(so.tsa.fit_imapa(y_int))

    t_grid = np.arange(48, dtype=np.float64)
    y_seas = 15.0 + 0.1 * t_grid + 2.5 * np.sin(2.0 * np.pi * t_grid / 4.0) + rng.normal(scale=0.3, size=48)
    _assert_readonly_mapping_contract(so.tsa.fit_auto_ces(y_seas, period=4, seasonality="none"))
    _assert_readonly_mapping_contract(
        so.tsa.fit_tbats(y_seas, seasonal_periods=[4], use_box_cox=False, use_arma_errors=False, max_iter=60)
    )
    panel = [
        {"unique_id": "s1", "ds": t_grid, "y": y_seas},
        {"unique_id": "s2", "ds": t_grid, "y": y_seas + 2.0},
    ]
    _assert_readonly_mapping_contract(
        so.tsa.forecast_panel(panel, models=["seasonal_naive", {"model": "theta", "period": 4}], horizon=3)
    )

    # 2. HierarchyMatrix / ReconcileResult / PermbuResult
    s_upper = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    hmat = so.tsa.HierarchyMatrix.from_upper(s_upper)
    _assert_readonly_mapping_contract(hmat)
    base_fc = np.array([[10.5, 11.2], [6.2, 6.8], [3.0, 3.2], [3.1, 3.3], [4.0, 4.1]], dtype=np.float64)
    resid_rec = rng.normal(scale=0.5, size=(40, 5))
    _assert_readonly_mapping_contract(
        so.tsa.reconcile_forecasts(hmat, base_fc, method="mint_shrink", residuals=resid_rec)
    )
    marg_samples = rng.normal(loc=base_fc[:, :, None], scale=0.4, size=(5, 2, 30)).transpose(1, 0, 2)
    _assert_readonly_mapping_contract(so.tsa.reconcile_permbu(hmat, marg_samples, resid_rec, seed=7))

    # 3. ChangepointResult / BocpdResult
    y_cpd = np.concatenate([rng.normal(0.0, 0.3, 40), rng.normal(4.0, 0.3, 40)])
    _assert_readonly_mapping_contract(so.tsa.pelt_detect(y_cpd, cost="l2", penalty="bic"))
    _assert_readonly_mapping_contract(so.tsa.bocpd_detect(y_cpd, model="normal", hazard=0.02))

    # 4. Macroeconometrics & Financial Risk Backtests
    t_midas = 60
    x_hf = rng.normal(size=(t_midas, 6))
    y_midas = 1.0 + 0.8 * x_hf @ np.array([0.35, 0.25, 0.18, 0.12, 0.06, 0.04]) + rng.normal(scale=0.2, size=t_midas)
    _assert_readonly_mapping_contract(so.tsa.fit_midas(y_midas, x_hf, weight="exp_almon", degree=2))

    x_ardl = np.cumsum(rng.normal(size=(80, 1)), axis=0)
    y_ardl = np.zeros(80, dtype=np.float64)
    for idx in range(1, 80):
        y_ardl[idx] = 0.6 * y_ardl[idx - 1] + 0.8 * x_ardl[idx, 0] - 0.3 * x_ardl[idx - 1, 0] + rng.normal(scale=0.3)
    _assert_readonly_mapping_contract(so.tsa.fit_ardl(y_ardl, x_ardl, p=1, q=[1], case="case_iii"))
    _assert_readonly_mapping_contract(so.tsa.politis_white_block_length(y_seas))

    e1 = rng.normal(scale=1.0, size=60)
    e2 = rng.normal(scale=1.2, size=60)
    _assert_readonly_mapping_contract(so.tsa.diebold_mariano_test(e1, e2, horizon=1))
    y_cw = rng.normal(size=60)
    _assert_readonly_mapping_contract(so.tsa.clark_west_test(y_cw, y_cw - e1, y_cw - e2, horizon=1))

    losses = rng.normal(loc=0.0, scale=1.0, size=200)
    var_fc = np.full(200, 1.6448536, dtype=np.float64)
    es_fc = np.full(200, 2.0627128, dtype=np.float64)
    _assert_readonly_mapping_contract(so.tsa.var_kupiec_test(losses, var_fc, alpha_tail=0.05))
    _assert_readonly_mapping_contract(so.tsa.var_christoffersen_test(losses, var_fc, alpha_tail=0.05))
    _assert_readonly_mapping_contract(so.tsa.es_mcneil_frey_test(losses, var_fc, es_fc, n_boot=50, seed=11))
    _assert_readonly_mapping_contract(so.tsa.es_acerbi_szekely_test(losses, var_fc, es_fc, alpha_tail=0.05))

    y_dfm = rng.normal(size=(48, 4))
    for r in range(48):
        if (r + 1) % 3 != 0:
            y_dfm[r, 3] = np.nan
    _assert_readonly_mapping_contract(so.tsa.fit_dfm_mq(y_dfm, n_factors=1, factor_order=1, n_monthly=3, n_quarterly=1, max_iter=20))

    # 5. Conformal Delta rich handles
    cal_y = rng.normal(size=80)
    cal_pred = cal_y + rng.normal(scale=0.5, size=80)
    cal_groups = np.repeat(np.array([0, 1], dtype=np.int64), 40)
    test_pred = rng.normal(size=20)
    test_groups = np.repeat(np.array([0, 1], dtype=np.int64), 10)
    _assert_readonly_mapping_contract(
        so.stats.mondrian_conformal_regression(cal_y, cal_pred, cal_groups, test_pred, test_groups, alpha=0.1)
    )
    cal_probs = rng.dirichlet([2.0, 2.0, 2.0], size=80)
    cal_labels = np.argmax(cal_probs, axis=1)
    test_probs = rng.dirichlet([2.0, 2.0, 2.0], size=20)
    _assert_readonly_mapping_contract(
        so.stats.mondrian_aps(cal_probs, cal_labels, cal_groups, test_probs, test_groups, alpha=0.1, seed=9)
    )
    _assert_readonly_mapping_contract(
        so.stats.aci_conformal(np.abs(cal_y - cal_pred), test_pred, test_pred + rng.normal(scale=0.5, size=20), alpha=0.1)
    )
    _assert_readonly_mapping_contract(
        so.stats.conformal_predictive_system(cal_y, cal_pred, test_pred)
    )
    lambdas = np.linspace(0.1, 0.9, 9)
    rcps_losses = (rng.uniform(size=(60, 9)) < (1.0 - lambdas)[None, :]).astype(np.float64)
    _assert_readonly_mapping_contract(
        so.stats.rcps_threshold(rcps_losses, lambdas, alpha=0.25, delta=0.1, bound="hoeffding_bentkus")
    )


def test_track2_wave_2d_causal_gp_rich_handles_readonly_mapping() -> None:
    """Verify all 15 Slice 2D (`learners`, `causal`, `bayes`) frozen handles implement read-only Mapping."""
    rng = np.random.default_rng(202614)

    # 1. learners: IsotonicResult, IsotonicCalibrator
    x_iso = np.linspace(0.0, 1.0, 50)
    y_iso = 2.0 * x_iso + rng.normal(scale=0.15, size=50)
    _assert_readonly_mapping_contract(so.learners.fit_isotonic(x_iso, y_iso))
    y_bin = (rng.uniform(size=50) < 1.0 / (1.0 + np.exp(-(4.0 * x_iso - 2.0)))).astype(np.float64)
    _assert_readonly_mapping_contract(so.learners.fit_isotonic_calibrator(x_iso, y_bin))

    # 2. causal: PropensityResult, DmlExtResult, DmlAposResult, DmlDidMultiResult,
    #            OrthoIvResult, DynamicDmlResult, RScorerResult, DiscoveryResult, GcmAttributionResult
    n = 120
    x_c = rng.normal(size=(n, 2))
    e_raw = 1.0 / (1.0 + np.exp(-0.4 * x_c[:, 0]))
    d_bin = (rng.uniform(size=n) < e_raw).astype(np.float64)
    y_c = 1.5 * d_bin + 0.6 * x_c[:, 0] + rng.normal(scale=0.5, size=n)
    _assert_readonly_mapping_contract(so.causal.process_propensity(e_raw, d_bin, calibration="isotonic"))
    _assert_readonly_mapping_contract(so.causal.fit_dml_pq(y_c, d_bin, x_c, quantile=0.5, n_folds=3, seed=7))

    d_multi = rng.integers(0, 3, size=n, dtype=np.int64)
    y_multi = 0.8 * d_multi + 0.5 * x_c[:, 0] + rng.normal(scale=0.5, size=n)
    _assert_readonly_mapping_contract(so.causal.fit_dml_apos(y_multi, d_multi, x_c, n_folds=3, seed=7))

    # Staggered multi-period DiD: 60 units x 3 periods
    n_u = 60
    x_u = rng.normal(size=(n_u, 2))
    cohorts_raw = np.repeat(np.array([-1, 2, 3], dtype=np.int64), 20)
    cohorts_u: list[int | None] = [None if c < 0 else int(c) for c in cohorts_raw]
    y_panel = np.zeros((n_u, 3), dtype=np.float64)
    for t_idx in range(3):
        t_val = t_idx + 1
        treated = ((cohorts_raw > 0) & (t_val >= cohorts_raw)).astype(np.float64)
        y_panel[:, t_idx] = 0.5 * x_u[:, 0] + 0.2 * t_val + 1.2 * treated + rng.normal(scale=0.4, size=n_u)
    _assert_readonly_mapping_contract(
        so.causal.fit_dml_did_multi(
            y_panel,
            time_periods=[1, 2, 3],
            cohorts=cohorts_u,
            x=x_u,
            n_folds=3,
            seed=7,
        )
    )

    z_iv = rng.normal(size=n)
    t_iv = 0.8 * z_iv + 0.4 * x_c[:, 0] + rng.normal(scale=0.5, size=n)
    y_iv = (1.0 + 0.5 * x_c[:, 0]) * t_iv + 0.3 * x_c[:, 1] + rng.normal(scale=0.5, size=n)
    _assert_readonly_mapping_contract(so.causal.fit_ortho_iv(y_iv, t_iv, z_iv, x_c[:, :1], w_ctrl=x_c[:, 1:], n_folds=3, seed=7))

    # Dynamic DML: 2 periods (lists of 2D matrices per period)
    x0_d = rng.normal(size=(n, 2))
    t0_d = 0.4 * x0_d[:, :1] + rng.normal(size=(n, 1))
    x1_d = 0.5 * x0_d + 0.6 * t0_d + rng.normal(scale=0.4, size=(n, 2))
    t1_d = 0.3 * x1_d[:, :1] + 0.3 * t0_d + rng.normal(size=(n, 1))
    y_dyn = 0.7 * t0_d[:, 0] + 1.1 * t1_d[:, 0] + 0.4 * x0_d[:, 0] + rng.normal(scale=0.4, size=n)
    _assert_readonly_mapping_contract(so.causal.fit_dynamic_dml(y_dyn, [t0_d, t1_d], [x0_d, x1_d], n_folds=3, seed=7))

    _assert_readonly_mapping_contract(
        so.causal.score_r_loss(y_c, d_bin, x_c, {"m1": np.full(n, 1.5), "m2": np.full(n, 0.5)}, n_folds=3, seed=7)
    )

    x_disc = np.zeros((100, 3), dtype=np.float64)
    x_disc[:, 0] = rng.normal(size=100)
    x_disc[:, 1] = 0.9 * x_disc[:, 0] + rng.normal(scale=0.3, size=100)
    x_disc[:, 2] = 0.9 * x_disc[:, 1] + rng.normal(scale=0.3, size=100)
    _assert_readonly_mapping_contract(so.causal.discover_pc(x_disc, node_names=["X", "Y", "Z"]))

    graph = so.causal.CausalGraph([("X", "Y"), ("Y", "Z")])
    scm = so.causal.StructuralCausalModel(graph)
    scm.set_mechanism("X", "empirical_root")
    scm.set_mechanism("Y", "linear_additive")
    scm.set_mechanism("Z", "linear_additive")
    scm.fit(x_disc, ["X", "Y", "Z"])
    _assert_readonly_mapping_contract(
        so.causal.intrinsic_causal_influence(scm, "Z", n_base=30, n_rand=20, n_permutations=20, seed=7)
    )

    # 3. bayes: ExactGpResult, HsgpResult, QuasiseparableGp1dResult, SparseGpResult
    t_gp = np.linspace(0.0, 4.0, 30)
    y_gp = np.sin(t_gp) + rng.normal(scale=0.1, size=30)
    _assert_readonly_mapping_contract(so.bayes.fit_exact_gp(t_gp[:, None], y_gp, optimize_hyperparams=False))
    _assert_readonly_mapping_contract(so.bayes.fit_hsgp(t_gp[:, None], y_gp, n_basis=10, optimize_hyperparams=False))
    _assert_readonly_mapping_contract(so.bayes.fit_quasiseparable_gp1d(t_gp, y_gp, optimize_hyperparams=False))
    _assert_readonly_mapping_contract(
        so.bayes.fit_sparse_gp(t_gp[:, None], y_gp, n_inducing=10, optimize_hyperparams=False, seed=7)
    )





