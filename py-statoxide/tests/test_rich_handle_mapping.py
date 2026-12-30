"""Frozen Rich Handle + Read-Only Mapping protocol tests (`PyReadonlyMapping`)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

import statoxide as so


def _assert_value_equal(got: object, expected: object) -> None:
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(got, expected)
    elif isinstance(expected, dict):
        assert isinstance(got, dict)
        assert list(got.keys()) == list(expected.keys())
        for k, v in expected.items():
            _assert_value_equal(got[k], v)
    elif isinstance(expected, list):
        assert isinstance(got, list) and len(got) == len(expected)
        for g_item, e_item in zip(got, expected, strict=True):
            _assert_value_equal(g_item, e_item)
    elif isinstance(expected, float) and np.isnan(expected):
        assert isinstance(got, float) and np.isnan(got)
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

