"""Wave 4 ecosystem oracle test suite for `so-learners` and `so-causal`.

Absorbs canonical datasets, edge cases, and live parity checks from mature Python
(`scikit-learn`, `lightgbm`, `dowhy`, `doubleml`, `econml`, `networkx`) and
R-inspired (`grf`, `sensemakr`, `policytree`) statistical and causal ecosystems.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import doubleml as dml
import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from doubleml.did.datasets import make_did_SZ2020
from doubleml.irm.datasets import make_ssm_data
from doubleml.plm.datasets import make_plr_CCDDHNR2018
from dowhy import CausalModel
from econml.data.dgps import ihdp_surface_A, ihdp_surface_B
from econml.dml import LinearDML, NonParamDML, SparseLinearDML
from econml.dr import DRLearner
from econml.sklearn_extensions.linear_model import StatsModelsLinearRegression
from scipy import stats
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_linnerud,
    load_wine,
)
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import statoxide as so

pytestmark = pytest.mark.oracle


@pytest.fixture
def _dowhy_nx_compat(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Bridge NetworkX >= 3.5 removal of `nx.algorithms.d_separated` for DoWhy 0.12."""
    if not hasattr(nx.algorithms, "d_separated"):
        monkeypatch.setattr(nx.algorithms, "d_separated", nx.is_d_separator, raising=False)
    yield


# ============================================================================
# 1. so-learners: RandomForestClassifier, HistGBDT, DecisionTree, RF, GRF
# ============================================================================


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("honesty", [False, True])
def test_random_forest_classifier_breast_cancer_vs_sklearn(
    criterion: str,
    honesty: bool,
) -> None:
    """Parity of `fit_random_forest_classifier` vs sklearn on `breast_cancer`."""
    bc = load_breast_cancer()
    X, y = bc.data, bc.target.astype(float)
    X_tr, X_te = X[:420], X[420:]
    y_tr, y_te = y[:420], y[420:]

    rf_so = so.learners.fit_random_forest_classifier(
        X_tr,
        y_tr,
        n_trees=80,
        criterion=criterion,
        max_depth=10,
        min_samples_leaf=4,
        max_features=6,
        honesty=honesty,
        honesty_fraction=0.5,
        sample_fraction=0.8,
        seed=42,
    )
    rf_sk = RandomForestClassifier(
        n_estimators=80,
        criterion=criterion,
        max_depth=10,
        min_samples_leaf=4,
        max_features=6,
        oob_score=True,
        random_state=42,
        n_jobs=2,
    ).fit(X_tr, y_tr.astype(int))

    prob_so = rf_so.predict_proba(X_te)
    prob_sk = rf_sk.predict_proba(X_te)[:, 1]
    assert np.all((prob_so >= 0.0) & (prob_so <= 1.0))

    auc_so = roc_auc_score(y_te, prob_so)
    auc_sk = roc_auc_score(y_te, prob_sk)
    acc_so = accuracy_score(y_te, rf_so.predict(X_te))
    acc_sk = accuracy_score(y_te, rf_sk.predict(X_te))
    assert auc_so > 0.96
    assert abs(auc_so - auc_sk) < 0.03
    assert acc_so > 0.90
    assert abs(acc_so - acc_sk) < 0.06

    # Threshold consistency across custom cutoffs
    for thr in (0.3, 0.5, 0.7):
        assert np.array_equal(rf_so.predict(X_te, threshold=thr), (prob_so >= thr).astype(np.int64))

    # OOB predictions, feature importances, forest weights identity, and to_dict()
    assert rf_so.n_trees == 80
    oob = rf_so.oob_predictions
    finite = np.isfinite(oob)
    assert float(np.mean(finite)) > 0.95
    assert roc_auc_score(y_tr[finite], oob[finite]) > 0.94

    fi = rf_so.feature_importances
    assert fi.shape == (X_tr.shape[1],)
    assert np.all(fi >= 0.0)
    assert abs(float(np.sum(fi)) - 1.0) < 1e-12

    w_mat = rf_so.forest_weights(X_te[:25])
    assert w_mat.shape == (25, len(y_tr))
    assert np.allclose(w_mat.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(np.clip(w_mat @ y_tr, 1e-12, 1.0 - 1e-12), prob_so[:25], atol=1e-11)

    d = rf_so.to_dict()
    assert d["n_trees"] == 80
    assert d["honesty"] is honesty
    assert abs(d["sample_fraction"] - 0.8) < 1e-12
    assert np.array_equal(d["feature_importances"], fi)


def test_random_forest_classifier_iris_wine_and_sample_weights() -> None:
    """`RandomForestClassifier` on binarized `iris` and `wine` plus sample weights."""
    # Binarized Iris (versicolor vs virginica, non-trivial boundary)
    iris = load_iris()
    mask_iv = iris.target != 0
    X_i = iris.data[mask_iv]
    y_i = (iris.target[mask_iv] == 2).astype(float)
    rng = np.random.default_rng(101)
    perm_i = rng.permutation(len(y_i))
    X_i, y_i = X_i[perm_i], y_i[perm_i]
    rf_i = so.learners.fit_random_forest_classifier(
        X_i[:75], y_i[:75], n_trees=60, honesty=False, sample_fraction=0.8, seed=42
    )
    rf_i_sk = RandomForestClassifier(
        n_estimators=60, min_samples_leaf=5, random_state=42, n_jobs=2
    ).fit(X_i[:75], y_i[:75].astype(int))
    assert accuracy_score(y_i[75:], rf_i.predict(X_i[75:])) >= 0.84
    assert (
        abs(
            roc_auc_score(y_i[75:], rf_i.predict_proba(X_i[75:]))
            - roc_auc_score(y_i[75:], rf_i_sk.predict_proba(X_i[75:])[:, 1])
        )
        < 0.08
    )

    # Binarized Wine (class 0 vs rest) + sample-weight probability shift check
    wine = load_wine()
    perm_w = rng.permutation(len(wine.target))
    X_w = wine.data[perm_w]
    y_w = (wine.target[perm_w] == 0).astype(float)
    X_wtr, X_wte = X_w[:130], X_w[130:]
    y_wtr, y_wte = y_w[:130], y_w[130:]

    rf_unw = so.learners.fit_random_forest_classifier(
        X_wtr, y_wtr, n_trees=80, honesty=False, sample_fraction=0.8, seed=42
    )
    assert roc_auc_score(y_wte, rf_unw.predict_proba(X_wte)) > 0.96

    # Upweighting positive class strongly shifts predicted probabilities upward
    w_pos = np.where(y_wtr == 1.0, 10.0, 1.0)
    rf_w = so.learners.fit_random_forest_classifier(
        X_wtr, y_wtr, n_trees=80, honesty=False, sample_fraction=0.8, weights=w_pos, seed=42
    )
    rf_w_sk = RandomForestClassifier(
        n_estimators=80, min_samples_leaf=5, random_state=42, n_jobs=2
    ).fit(X_wtr, y_wtr.astype(int), sample_weight=w_pos)
    assert float(np.mean(rf_w.predict_proba(X_wte))) > float(np.mean(rf_unw.predict_proba(X_wte)))
    assert (
        abs(
            roc_auc_score(y_wte, rf_w.predict_proba(X_wte))
            - roc_auc_score(y_wte, rf_w_sk.predict_proba(X_wte)[:, 1])
        )
        < 0.04
    )


def test_hist_gbdt_regressor_huber_quantile_regularization_and_weights() -> None:
    """`HistGbdtRegressor` Huber, Quantile, L1, subsampling, early stopping, and weights."""
    rng = np.random.default_rng(202)

    # 1. Huber loss robustness against 5% severe outliers vs LightGBM
    n = 600
    X = rng.normal(size=(n, 5))
    y_clean_tr = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] + rng.normal(0.0, 0.4, n)
    y_out = y_clean_tr.copy()
    y_out[:30] += 40.0
    X_te = rng.normal(size=(250, 5))
    y_te = 2.0 * X_te[:, 0] - 1.5 * X_te[:, 1] + 0.8 * X_te[:, 2]

    g_l2 = so.learners.fit_hist_gbdt_regressor(
        X, y_out, loss="l2", n_estimators=60, learning_rate=0.08, min_samples_leaf=15, seed=42
    )
    g_huber = so.learners.fit_hist_gbdt_regressor(
        X,
        y_out,
        loss="huber",
        huber_delta=1.0,
        n_estimators=60,
        learning_rate=0.08,
        min_samples_leaf=15,
        seed=42,
    )
    g_huber_lgb = lgb.LGBMRegressor(
        objective="huber",
        alpha=1.0,
        n_estimators=60,
        learning_rate=0.08,
        min_child_samples=15,
        random_state=42,
        verbose=-1,
        n_jobs=2,
    ).fit(X, y_out)

    rmse_l2 = float(np.sqrt(np.mean((g_l2.predict(X_te) - y_te) ** 2)))
    rmse_huber = float(np.sqrt(np.mean((g_huber.predict(X_te) - y_te) ** 2)))
    rmse_lgb = float(np.sqrt(np.mean((g_huber_lgb.predict(X_te) - y_te) ** 2)))
    assert rmse_huber < 0.4 * rmse_l2
    assert rmse_huber < 0.85
    assert abs(rmse_huber - rmse_lgb) < 0.50

    # 2. Quantile loss (0.1, 0.5, 0.9) on heteroskedastic DGP vs sklearn & LightGBM
    Xh = rng.uniform(0.0, 2.0, size=(1200, 3))
    yh = 1.5 * Xh[:, 0] + rng.normal(0.0, 0.25 + 0.75 * Xh[:, 0], 1200)
    Xht = rng.uniform(0.1, 1.9, size=(300, 3))
    yht = 1.5 * Xht[:, 0] + rng.normal(0.0, 0.25 + 0.75 * Xht[:, 0], 300)

    q_preds: dict[float, np.ndarray] = {}
    for q in (0.1, 0.5, 0.9):
        gq_so = so.learners.fit_hist_gbdt_regressor(
            Xh,
            yh,
            loss="quantile",
            quantile_alpha=q,
            n_estimators=80,
            learning_rate=0.08,
            max_leaves=15,
            min_samples_leaf=20,
            seed=42,
        )
        gq_sk = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=80,
            learning_rate=0.08,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            random_state=42,
        ).fit(Xh, yh)
        gq_lgb = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=80,
            learning_rate=0.08,
            num_leaves=15,
            min_child_samples=20,
            random_state=42,
            verbose=-1,
            n_jobs=2,
        ).fit(Xh, yh)
        ps = gq_so.predict(Xht)
        pk = gq_sk.predict(Xht)
        pl = gq_lgb.predict(Xht)
        q_preds[q] = ps

        def _pinball(yp: np.ndarray, tau: float = q) -> float:
            err = yht - yp
            return float(np.mean(np.maximum(tau * err, (tau - 1.0) * err)))

        assert abs(_pinball(ps) - _pinball(pk)) < 0.03
        assert abs(_pinball(ps) - _pinball(pl)) < 0.03
        assert np.corrcoef(ps, pk)[0, 1] > 0.85

    assert float(np.mean(q_preds[0.1] < q_preds[0.5])) > 0.95
    assert float(np.mean(q_preds[0.5] < q_preds[0.9])) > 0.95
    cov_80 = float(np.mean((q_preds[0.1] <= yht) & (yht <= q_preds[0.9])))
    assert 0.70 <= cov_80 <= 0.90

    # 3. L1 reg, subsample < 1, colsample < 1, early stopping, weights & to_dict on `diabetes`
    diab = load_diabetes()
    Xd_tr, Xd_te = diab.data[:340], diab.data[340:]
    yd_tr, yd_te = diab.target[:340], diab.target[340:]

    g_no_l1 = so.learners.fit_hist_gbdt_regressor(
        Xd_tr, yd_tr, n_estimators=60, l1_reg=0.0, l2_reg=1.0, min_samples_leaf=10, seed=42
    )
    g_l1 = so.learners.fit_hist_gbdt_regressor(
        Xd_tr, yd_tr, n_estimators=60, l1_reg=40.0, l2_reg=1.0, min_samples_leaf=10, seed=42
    )
    assert float(np.std(g_l1.predict(Xd_te))) < float(np.std(g_no_l1.predict(Xd_te)))

    g_sub1 = so.learners.fit_hist_gbdt_regressor(
        Xd_tr,
        yd_tr,
        n_estimators=70,
        learning_rate=0.06,
        subsample=0.75,
        colsample=0.7,
        min_samples_leaf=10,
        seed=42,
    )
    g_sub2 = so.learners.fit_hist_gbdt_regressor(
        Xd_tr,
        yd_tr,
        n_estimators=70,
        learning_rate=0.06,
        subsample=0.75,
        colsample=0.7,
        min_samples_leaf=10,
        seed=42,
    )
    assert np.allclose(g_sub1.predict(Xd_te), g_sub2.predict(Xd_te), atol=0.0)
    assert r2_score(yd_te, g_sub1.predict(Xd_te)) > 0.35

    g_es = so.learners.fit_hist_gbdt_regressor(
        Xd_tr,
        yd_tr,
        n_estimators=300,
        learning_rate=0.1,
        max_leaves=15,
        min_samples_leaf=10,
        early_stopping_rounds=8,
        validation_fraction=0.2,
        seed=42,
    )
    assert 0 < g_es.best_iteration < 300
    assert g_es.n_trees == g_es.best_iteration
    d_es = g_es.to_dict()
    assert d_es["n_trees"] == g_es.n_trees
    assert d_es["best_iteration"] == g_es.best_iteration
    assert np.array_equal(d_es["feature_importances"], g_es.feature_importances)
    assert abs(float(np.sum(g_es.feature_importances)) - 1.0) < 1e-12

    # Sample weights parity vs sklearn + exact constant-weight scale invariance when l2_reg=0
    wd = rng.uniform(0.5, 4.0, size=len(yd_tr))
    g_w_so = so.learners.fit_hist_gbdt_regressor(
        Xd_tr, yd_tr, weights=wd, n_estimators=50, learning_rate=0.08, min_samples_leaf=10, seed=42
    )
    g_w_sk = HistGradientBoostingRegressor(
        max_iter=50, learning_rate=0.08, min_samples_leaf=10, random_state=42
    ).fit(Xd_tr, yd_tr, sample_weight=wd)
    assert np.corrcoef(g_w_so.predict(Xd_te), g_w_sk.predict(Xd_te))[0, 1] > 0.90

    g_unw0 = so.learners.fit_hist_gbdt_regressor(
        Xd_tr, yd_tr, n_estimators=25, l2_reg=0.0, min_samples_leaf=10, seed=42
    )
    g_w2 = so.learners.fit_hist_gbdt_regressor(
        Xd_tr,
        yd_tr,
        weights=np.full(len(yd_tr), 3.0),
        n_estimators=25,
        l2_reg=0.0,
        min_samples_leaf=10,
        seed=42,
    )
    assert np.allclose(g_unw0.predict(Xd_te), g_w2.predict(Xd_te), atol=1e-11)

    # Canonical `linnerud` regression check
    lin = load_linnerud()
    g_lin = so.learners.fit_hist_gbdt_regressor(
        lin.data, lin.target[:, 0], n_estimators=40, min_samples_leaf=3, max_leaves=7, seed=42
    )
    assert np.all(np.isfinite(g_lin.predict(lin.data)))
    assert r2_score(lin.target[:, 0], g_lin.predict(lin.data)) > 0.50


def test_hist_gbdt_early_stopping_zero_best_iteration_pure_noise() -> None:
    """When no boosting iteration improves on `init_score`, early stopping keeps 0 trees."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 10))
    y = rng.normal(0.0, 1.0, size=300)
    m = so.learners.fit_hist_gbdt_regressor(
        X,
        y,
        n_estimators=50,
        learning_rate=1.0,
        max_leaves=31,
        min_samples_leaf=5,
        early_stopping_rounds=4,
        validation_fraction=0.2,
        seed=42,
    )
    assert m.best_iteration == 0
    assert m.n_trees == 0


def test_hist_gbdt_classifier_monotone_early_stopping_weights_and_raw_margins() -> None:
    """`HistGbdtClassifier` monotone constraints, early stopping, weights, `predict_raw`, cutoffs."""
    rng = np.random.default_rng(303)

    # 1. Strict monotonicity on both predict_raw and predict_proba (sklearn/LightGBM pattern)
    Xm = rng.normal(size=(1200, 3))
    logits_m = 2.0 * Xm[:, 0] + np.sin(3.0 * Xm[:, 1]) - 1.8 * Xm[:, 2]
    ym = (rng.uniform(size=1200) < 1.0 / (1.0 + np.exp(-logits_m))).astype(float)

    gcm = so.learners.fit_hist_gbdt_classifier(
        Xm, ym, n_estimators=60, learning_rate=0.1, monotone_cst=[1, 0, -1], seed=42
    )
    grid = np.linspace(-2.5, 2.5, 60)
    for x1_val in (-1.0, 0.0, 1.0):
        X_inc = np.column_stack([grid, np.full_like(grid, x1_val), np.zeros_like(grid)])
        X_dec = np.column_stack([np.zeros_like(grid), np.full_like(grid, x1_val), grid])
        assert np.all(np.diff(gcm.predict_raw(X_inc)) >= -1e-12)
        assert np.all(np.diff(gcm.predict_proba(X_inc)) >= -1e-12)
        assert np.all(np.diff(gcm.predict_raw(X_dec)) <= 1e-12)
        assert np.all(np.diff(gcm.predict_proba(X_dec)) <= 1e-12)

    # 2. breast_cancer: early_stopping_rounds, sample weights, predict_raw -> sigmoid, thresholds
    bc = load_breast_cancer()
    X_tr, X_te = bc.data[:420], bc.data[420:]
    y_tr, y_te = bc.target[:420].astype(float), bc.target[420:].astype(float)
    w_tr = np.where(y_tr == 1.0, 2.5, 1.0)

    gc_so = so.learners.fit_hist_gbdt_classifier(
        X_tr,
        y_tr,
        n_estimators=200,
        learning_rate=0.08,
        min_samples_leaf=10,
        l1_reg=0.1,
        subsample=0.85,
        colsample=0.85,
        early_stopping_rounds=10,
        validation_fraction=0.2,
        weights=w_tr,
        seed=42,
    )
    gc_sk = HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.08, min_samples_leaf=10, random_state=42
    ).fit(X_tr, y_tr.astype(int), sample_weight=w_tr)
    gc_lgb = lgb.LGBMClassifier(
        n_estimators=80,
        learning_rate=0.08,
        min_child_samples=10,
        random_state=42,
        verbose=-1,
        n_jobs=2,
    ).fit(X_tr, y_tr.astype(int), sample_weight=w_tr)

    assert 0 < gc_so.best_iteration <= 200
    assert gc_so.n_trees == gc_so.best_iteration

    raw = gc_so.predict_raw(X_te)
    proba = gc_so.predict_proba(X_te)
    expected_proba = np.clip(1.0 / (1.0 + np.exp(-raw)), 1e-12, 1.0 - 1e-12)
    assert np.allclose(proba, expected_proba, atol=1e-14)

    p30 = gc_so.predict(X_te, threshold=0.3)
    p50 = gc_so.predict(X_te, threshold=0.5)
    p70 = gc_so.predict(X_te, threshold=0.7)
    assert np.array_equal(p30, (proba >= 0.3).astype(np.int64))
    assert np.array_equal(p50, (proba >= 0.5).astype(np.int64))
    assert np.array_equal(p70, (proba >= 0.7).astype(np.int64))
    assert int(p30.sum()) >= int(p50.sum()) >= int(p70.sum())

    auc_so = roc_auc_score(y_te, proba)
    auc_sk = roc_auc_score(y_te, gc_sk.predict_proba(X_te)[:, 1])
    auc_lgb = roc_auc_score(y_te, gc_lgb.predict_proba(X_te)[:, 1])
    assert auc_so > 0.97
    assert abs(auc_so - auc_sk) < 0.03
    assert abs(auc_so - auc_lgb) < 0.03

    d_c = gc_so.to_dict()
    assert d_c["n_trees"] == gc_so.n_trees
    assert d_c["best_iteration"] == gc_so.best_iteration
    assert np.array_equal(d_c["feature_importances"], gc_so.feature_importances)


def test_decision_tree_and_rf_regressor_weights_pruning_honesty_and_edge_cases() -> None:
    """Exact sklearn parity for weighted trees, pruning, structure, honesty, and edge cases."""
    rng = np.random.default_rng(404)
    diab = load_diabetes()
    Xd_tr, Xd_te = diab.data[:300], diab.data[300:]
    yd_tr, yd_te = diab.target[:300], diab.target[300:]
    wd = rng.uniform(0.5, 3.0, size=len(yd_tr))

    # 1. Weighted DecisionTreeRegressor exact match vs sklearn (predictions, structure, importances)
    dt_so = so.learners.fit_decision_tree_regressor(
        Xd_tr, yd_tr, max_depth=4, min_samples_leaf=5, weights=wd, seed=42
    )
    dt_sk = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=42).fit(
        Xd_tr, yd_tr, sample_weight=wd
    )
    assert np.allclose(dt_so.predict(Xd_te), dt_sk.predict(Xd_te), atol=1e-11)
    assert dt_so.n_nodes == dt_sk.tree_.node_count
    assert dt_so.depth == dt_sk.get_depth()
    assert dt_so.n_leaves == dt_sk.get_n_leaves()
    assert np.allclose(dt_so.feature_importances, dt_sk.feature_importances_, atol=1e-12)

    # Integer weight replication identity (min_samples_leaf=1) & constant-weight scale invariance
    X_syn = rng.normal(size=(90, 4))
    y_syn = 2.0 * X_syn[:, 0] - X_syn[:, 1] + rng.normal(0.0, 0.3, 90)
    w_int = rng.integers(1, 4, size=90).astype(float)
    X_rep = np.repeat(X_syn, w_int.astype(int), axis=0)
    y_rep = np.repeat(y_syn, w_int.astype(int), axis=0)
    t_w1 = so.learners.fit_decision_tree_regressor(
        X_syn, y_syn, max_depth=3, min_samples_leaf=1, weights=w_int
    )
    t_rep = so.learners.fit_decision_tree_regressor(X_rep, y_rep, max_depth=3, min_samples_leaf=1)
    X_syn_te = rng.normal(size=(40, 4))
    assert np.allclose(t_w1.predict(X_syn_te), t_rep.predict(X_syn_te), atol=1e-12)

    t_c1 = so.learners.fit_decision_tree_regressor(
        X_syn, y_syn, max_depth=4, min_samples_leaf=5, weights=np.ones(90)
    )
    t_c5 = so.learners.fit_decision_tree_regressor(
        X_syn, y_syn, max_depth=4, min_samples_leaf=5, weights=np.full(90, 5.0)
    )
    assert np.allclose(t_c1.predict(X_syn_te), t_c5.predict(X_syn_te), atol=1e-12)

    # 2. min_impurity_decrease exact parity vs sklearn (regressor & Gini/Entropy classifier)
    dt_pr_so = so.learners.fit_decision_tree_regressor(
        Xd_tr, yd_tr, max_depth=6, min_samples_leaf=5, min_impurity_decrease=50.0, seed=42
    )
    dt_pr_sk = DecisionTreeRegressor(
        max_depth=6, min_samples_leaf=5, min_impurity_decrease=50.0, random_state=42
    ).fit(Xd_tr, yd_tr)
    assert dt_pr_so.n_leaves == dt_pr_sk.get_n_leaves()
    assert np.allclose(dt_pr_so.predict(Xd_te), dt_pr_sk.predict(Xd_te), atol=1e-11)

    bc = load_breast_cancer()
    Xbc_tr, Xbc_te = bc.data[:400], bc.data[400:]
    ybc_tr, ybc_te = bc.target[:400].astype(float), bc.target[400:].astype(float)
    wbc = rng.uniform(0.5, 3.0, size=len(ybc_tr))

    dtc_w_so = so.learners.fit_decision_tree_classifier(
        Xbc_tr, ybc_tr, criterion="gini", max_depth=3, min_samples_leaf=10, weights=wbc, seed=42
    )
    dtc_w_sk = DecisionTreeClassifier(
        criterion="gini", max_depth=3, min_samples_leaf=10, random_state=42
    ).fit(Xbc_tr, ybc_tr.astype(int), sample_weight=wbc)
    assert np.allclose(
        dtc_w_so.predict_proba(Xbc_te), dtc_w_sk.predict_proba(Xbc_te)[:, 1], atol=1e-12
    )
    assert np.allclose(dtc_w_so.feature_importances, dtc_w_sk.feature_importances_, atol=1e-12)

    # Entropy uses natural log (ln) in so-learners vs log2 in sklearn (ln(2) scaling factor)
    dtc_e_so = so.learners.fit_decision_tree_classifier(
        Xbc_tr,
        ybc_tr,
        criterion="entropy",
        max_depth=4,
        min_samples_leaf=5,
        min_impurity_decrease=0.05 * float(np.log(2.0)),
        seed=42,
    )
    dtc_e_sk = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        min_samples_leaf=5,
        min_impurity_decrease=0.05,
        random_state=42,
    ).fit(Xbc_tr, ybc_tr.astype(int))
    assert dtc_e_so.n_leaves == dtc_e_sk.get_n_leaves()
    assert np.allclose(
        dtc_e_so.predict_proba(Xbc_te),
        np.clip(dtc_e_sk.predict_proba(Xbc_te)[:, 1], 1e-12, 1.0 - 1e-12),
        atol=1e-11,
    )

    # 3. apply_leaf_ids, max_features, to_dict(), and honest_split_fraction
    leaf_ids = dt_so.apply_leaf_ids(Xd_te)
    preds = dt_so.predict(Xd_te)
    tree_dict = dt_so.to_dict()
    assert tree_dict["n_nodes"] == dt_so.n_nodes
    assert tree_dict["depth"] == dt_so.depth
    assert tree_dict["n_leaves"] == dt_so.n_leaves
    nodes = tree_dict["nodes"]
    for lid in np.unique(leaf_ids):
        assert nodes[int(lid)]["is_leaf"] is True
        same_leaf = preds[leaf_ids == lid]
        assert np.allclose(same_leaf, nodes[int(lid)]["value"], atol=1e-12)

    cls_leaf_ids = dtc_w_so.apply_leaf_ids(Xbc_te)
    cls_dict = dtc_w_so.to_dict()
    assert cls_dict["n_leaves"] == dtc_w_so.n_leaves
    for lid in np.unique(cls_leaf_ids):
        assert cls_dict["nodes"][int(lid)]["is_leaf"] is True

    # Honest single trees (regressor & classifier) determinism and out-of-sample accuracy
    X_h = rng.normal(size=(700, 4))
    y_h = 2.0 * np.sin(X_h[:, 0]) + 1.5 * X_h[:, 1] + rng.normal(0.0, 0.3, 700)
    dt_hon = so.learners.fit_decision_tree_regressor(
        X_h[:500],
        y_h[:500],
        max_depth=5,
        min_samples_leaf=5,
        max_features=3,
        honest_split_fraction=0.5,
        seed=7,
    )
    dt_hon2 = so.learners.fit_decision_tree_regressor(
        X_h[:500],
        y_h[:500],
        max_depth=5,
        min_samples_leaf=5,
        max_features=3,
        honest_split_fraction=0.5,
        seed=7,
    )
    assert np.allclose(dt_hon.predict(X_h[500:]), dt_hon2.predict(X_h[500:]), atol=0.0)
    assert r2_score(y_h[500:], dt_hon.predict(X_h[500:])) > 0.65

    dtc_hon = so.learners.fit_decision_tree_classifier(
        Xbc_tr, ybc_tr, max_depth=4, min_samples_leaf=5, honest_split_fraction=0.5, seed=7
    )
    assert accuracy_score(ybc_te, dtc_hon.predict(Xbc_te)) > 0.85

    # 4. Edge cases absorbed from sklearn/tree/tests/test_tree.py (constant features & constant y)
    t_zero = so.learners.fit_decision_tree_regressor(
        np.zeros((30, 3)), yd_tr[:30], min_samples_leaf=2
    )
    assert t_zero.n_leaves == 1
    assert np.allclose(t_zero.predict(np.zeros((5, 3))), float(np.mean(yd_tr[:30])), atol=1e-12)

    t_const = so.learners.fit_decision_tree_regressor(
        Xd_tr[:30], np.full(30, 7.25), min_samples_leaf=2
    )
    assert t_const.n_leaves == 1
    assert np.allclose(t_const.predict(Xd_te[:5]), 7.25, atol=1e-12)

    # 5. Honest RandomForestRegressor: OOB predictions, weights, max_features, to_dict on `diabetes`
    rf_hon = so.learners.fit_random_forest_regressor(
        Xd_tr,
        yd_tr,
        n_trees=100,
        max_features=4,
        min_samples_leaf=5,
        honesty=True,
        honesty_fraction=0.5,
        sample_fraction=0.7,
        weights=wd,
        seed=42,
    )
    rf_sk_r = RandomForestRegressor(
        n_estimators=100,
        max_features=4,
        min_samples_leaf=5,
        oob_score=True,
        random_state=42,
        n_jobs=2,
    ).fit(Xd_tr, yd_tr, sample_weight=wd)
    oob_r = rf_hon.oob_predictions
    fin_r = np.isfinite(oob_r)
    assert float(np.mean(fin_r)) > 0.95
    assert r2_score(yd_tr[fin_r], oob_r[fin_r]) > 0.30
    assert (
        abs(r2_score(yd_te, rf_hon.predict(Xd_te)) - r2_score(yd_te, rf_sk_r.predict(Xd_te))) < 0.10
    )
    d_rf = rf_hon.to_dict()
    assert d_rf["n_trees"] == 100
    assert d_rf["honesty"] is True
    assert np.array_equal(d_rf["oob_predictions"], oob_r)
    assert np.array_equal(d_rf["feature_importances"], rf_hon.feature_importances)


def test_decision_tree_regressor_zero_weight_equivalence_vs_sklearn() -> None:
    """Zero-weight observations in `DecisionTreeRegressor` must match dropping those rows."""
    diab = load_diabetes()
    X_tr, y_tr = diab.data[:100], diab.target[:100]
    X_te = diab.data[100:150]
    w = np.ones(100)
    w[:20] = 0.0

    # Confirm sklearn satisfies exact zero-weight equivalence
    sk_w = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=42).fit(
        X_tr, y_tr, sample_weight=w
    )
    sk_d = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=42).fit(
        X_tr[20:], y_tr[20:]
    )
    assert np.allclose(sk_w.predict(X_te), sk_d.predict(X_te), atol=1e-12)

    so_w = so.learners.fit_decision_tree_regressor(
        X_tr, y_tr, max_depth=3, min_samples_leaf=5, weights=w, seed=42
    )
    so_d = so.learners.fit_decision_tree_regressor(
        X_tr[20:], y_tr[20:], max_depth=3, min_samples_leaf=5, seed=42
    )
    assert so_w.n_leaves == so_d.n_leaves
    assert np.allclose(so_w.predict(X_te), so_d.predict(X_te), atol=1e-12)


def test_decision_tree_classifier_zero_weight_equivalence_vs_sklearn() -> None:
    """Zero-weight observations in `DecisionTreeClassifier` must match dropping those rows."""
    bc = load_breast_cancer()
    X_tr, y_tr = bc.data[:120], bc.target[:120].astype(float)
    X_te = bc.data[120:200]
    w = np.ones(120)
    w[:25] = 0.0

    sk_w = DecisionTreeClassifier(
        criterion="gini", max_depth=3, min_samples_leaf=5, random_state=42
    )
    sk_w.fit(X_tr, y_tr.astype(int), sample_weight=w)
    sk_d = DecisionTreeClassifier(
        criterion="gini", max_depth=3, min_samples_leaf=5, random_state=42
    )
    sk_d.fit(X_tr[25:], y_tr[25:].astype(int))
    assert np.allclose(sk_w.predict_proba(X_te)[:, 1], sk_d.predict_proba(X_te)[:, 1], atol=1e-12)

    so_w = so.learners.fit_decision_tree_classifier(
        X_tr, y_tr, criterion="gini", max_depth=3, min_samples_leaf=5, weights=w, seed=42
    )
    so_d = so.learners.fit_decision_tree_classifier(
        X_tr[25:], y_tr[25:], criterion="gini", max_depth=3, min_samples_leaf=5, seed=42
    )
    assert so_w.n_leaves == so_d.n_leaves
    assert np.allclose(so_w.predict_proba(X_te), so_d.predict_proba(X_te), atol=1e-12)


def test_decision_tree_xor_zero_root_gain_vs_sklearn() -> None:
    """Absorbed `sklearn/tree/tests/test_tree.py::test_xor`: CART must solve symmetric XOR."""
    gx, gy = np.indices((10, 10))
    X_xor = np.column_stack([gx.ravel().astype(float), gy.ravel().astype(float)])
    y_xor = (((gx < 5) & (gy < 5)) | ((gx >= 5) & (gy >= 5))).ravel().astype(float)

    t_sk = DecisionTreeClassifier(max_depth=4, min_samples_leaf=1, random_state=42).fit(
        X_xor, y_xor.astype(int)
    )
    assert accuracy_score(y_xor, t_sk.predict(X_xor)) == 1.0

    t_so = so.learners.fit_decision_tree_classifier(
        X_xor, y_xor, max_depth=4, min_samples_leaf=1, seed=42
    )
    assert accuracy_score(y_xor, t_so.predict(X_xor)) == 1.0


def test_grf_pre_orthogonalized_custom_quantiles_and_kernel_weight_identities() -> None:
    """GRF `forest_weights` exact kernel identities, `predict_point`, custom quantiles & `y_hat`."""
    rng = np.random.default_rng(505)
    n, p = 450, 4
    X = rng.uniform(-1.0, 1.0, size=(n, p))
    X_te = rng.uniform(-0.85, 0.85, size=(20, p))

    # 1. GrfRegressionForest: exact W @ y == predict_point == predict()["predictions"]
    y_reg = 2.0 * X[:, 0] + np.cos(np.pi * X[:, 1]) + rng.normal(0.0, 0.35, n)
    grf_reg = so.learners.fit_grf_regression_forest(X, y_reg, n_trees=80, seed=42)
    assert grf_reg.n_trees == 80
    pp_reg = grf_reg.predict_point(X_te)
    full_reg = grf_reg.predict(X_te, alpha=0.05)
    assert np.allclose(pp_reg, full_reg["predictions"], atol=1e-14)
    w_reg = grf_reg.forest_weights(X_te)
    assert np.allclose(w_reg.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(w_reg @ y_reg, pp_reg, atol=1e-12)

    # 2. GrfQuantileForest: split_quantiles, custom query quantiles & exact weighted-CDF identity
    train_qs = [0.25, 0.5, 0.75]
    query_qs = [0.1, 0.33, 0.67, 0.9]
    grf_q = so.learners.fit_grf_quantile_forest(X, y_reg, quantiles=train_qs, n_trees=80, seed=42)
    assert np.allclose(grf_q.split_quantiles, train_qs, atol=1e-14)
    q_custom = grf_q.predict(X_te, quantiles=query_qs)
    assert q_custom.shape == (len(X_te), len(query_qs))
    assert np.all(np.diff(q_custom, axis=1) >= -1e-12)

    w_q = grf_q.forest_weights(X_te)
    order = np.argsort(y_reg)
    y_sorted = y_reg[order]
    for i in range(len(X_te)):
        cdf = np.cumsum(w_q[i][order])
        for j, tau in enumerate(query_qs):
            idx = min(int(np.searchsorted(cdf, tau, side="left")), n - 1)
            assert abs(y_sorted[idx] - q_custom[i, j]) < 1e-12

    # 3. GrfCausalForest: pre-orthogonalized (y_hat, w_hat) & exact centered Robinson weight identity
    e_true = 1.0 / (1.0 + np.exp(-0.6 * X[:, 0]))
    w_bin = (rng.uniform(size=n) < e_true).astype(float)
    tau_fn = 1.5 + 1.2 * X[:, 0]
    m_true = 1.0 + 0.8 * X[:, 1] + tau_fn * e_true
    y_cf = 1.0 + 0.8 * X[:, 1] + tau_fn * w_bin + rng.normal(0.0, 0.35, n)

    grf_cf_ext = so.learners.fit_grf_causal_forest(
        X, y_cf, w_bin, y_hat=m_true, w_hat=e_true, n_trees=80, seed=42
    )
    assert grf_cf_ext.n_trees == 80
    assert grf_cf_ext.y_hat is None and grf_cf_ext.w_hat is None
    pp_cf = grf_cf_ext.predict_point(X_te)
    assert np.allclose(pp_cf, grf_cf_ext.predict(X_te)["predictions"], atol=1e-14)

    w_cf = grf_cf_ext.forest_weights(X_te)
    yt_cf = y_cf - m_true
    wt_cf = w_bin - e_true
    for i in range(len(X_te)):
        a = w_cf[i]
        wb = float(np.sum(a * wt_cf))
        yb = float(np.sum(a * yt_cf))
        tau_i = float(np.sum(a * (wt_cf - wb) * (yt_cf - yb)) / np.sum(a * (wt_cf - wb) ** 2))
        assert abs(tau_i - pp_cf[i]) < 1e-12

    # Auto-orthogonalized GRF Causal Forest exposes y_hat/w_hat and satisfies same exact identity
    grf_cf_auto = so.learners.fit_grf_causal_forest(X, y_cf, w_bin, n_trees=60, seed=42)
    assert grf_cf_auto.y_hat is not None and len(grf_cf_auto.y_hat) == n
    assert grf_cf_auto.w_hat is not None and len(grf_cf_auto.w_hat) == n
    with pytest.raises(ValueError, match="y_hat"):
        so.learners.fit_grf_causal_forest(X, y_cf, w_bin, y_hat=m_true, w_hat=None)

    # 4. GrfIvForest: pre-orthogonalized (y_hat, w_hat, z_hat) & exact centered local Wald identity
    z_iv = rng.binomial(1, 0.5, size=n).astype(float)
    u_iv = rng.normal(0.0, 0.4, size=n)
    w_iv = ((0.8 * z_iv + 0.4 * u_iv + rng.normal(0.0, 0.3, n)) > 0.3).astype(float)
    y_iv = 1.0 + X[:, 1] + (2.0 + 1.0 * X[:, 0]) * w_iv + u_iv + rng.normal(0.0, 0.3, n)
    yh_iv = np.full(n, float(np.mean(y_iv)))
    wh_iv = np.full(n, float(np.mean(w_iv)))
    zh_iv = np.full(n, float(np.mean(z_iv)))

    grf_iv = so.learners.fit_grf_iv_forest(
        X, y_iv, w_iv, z_iv, y_hat=yh_iv, w_hat=wh_iv, z_hat=zh_iv, n_trees=80, seed=42
    )
    pp_iv = grf_iv.predict_point(X_te)
    assert np.allclose(pp_iv, grf_iv.predict(X_te)["predictions"], atol=1e-14)
    w_ivm = grf_iv.forest_weights(X_te)
    yti, wti, zti = y_iv - yh_iv, w_iv - wh_iv, z_iv - zh_iv
    for i in range(len(X_te)):
        a = w_ivm[i]
        yb, wb, zb = float(np.sum(a * yti)), float(np.sum(a * wti)), float(np.sum(a * zti))
        num = float(np.sum(a * (zti - zb) * (yti - yb)))
        den = float(np.sum(a * (zti - zb) * (wti - wb)))
        assert abs(num / den - pp_iv[i]) < 1e-12
    assert abs(grf_iv.global_late - 2.0) < 0.25
    with pytest.raises(ValueError, match="z_hat"):
        so.learners.fit_grf_iv_forest(X, y_iv, w_iv, z_iv, y_hat=yh_iv, w_hat=wh_iv, z_hat=None)


# ============================================================================
# 2. so-causal: SCM / CausalGraph, Refuters, Sensitivity, E-Value, Matching
# ============================================================================


@pytest.mark.usefixtures("_dowhy_nx_compat")
def test_bootstrap_and_dummy_outcome_refuters_vs_dowhy() -> None:
    """Live parity of `bootstrap_refuter` and `dummy_outcome_refuter` against DoWhy."""
    rng = np.random.default_rng(606)
    n = 700
    X = rng.normal(size=(n, 2))
    D = (0.5 * X[:, 0] + rng.normal(size=n) > 0.0).astype(float)
    Y = 2.4 * D + 1.3 * X[:, 0] - 0.7 * X[:, 1] + rng.normal(0.0, 0.5, size=n)

    def ols_ate(y_a: np.ndarray, d_a: np.ndarray, x_a: np.ndarray) -> float:
        design = np.column_stack([np.ones(len(y_a)), d_a, x_a])
        return float(np.linalg.lstsq(design, y_a, rcond=None)[0][1])

    boot_so = so.causal.bootstrap_refuter(Y, D, X, ols_ate, n_sims=40, alpha=0.05, seed=42)
    dummy_so = so.causal.dummy_outcome_refuter(Y, D, X, ols_ate, n_sims=40, alpha=0.05, seed=42)

    df = pd.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "d": D, "y": Y})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cm = CausalModel(data=df, treatment="d", outcome="y", common_causes=["x0", "x1"])
        ident = cm.identify_effect()
        dw_est = cm.estimate_effect(ident, method_name="backdoor.linear_regression")
        dw_boot = cm.refute_estimate(
            ident,
            dw_est,
            method_name="bootstrap_refuter",
            num_simulations=30,
            noise=0.0,
            random_state=42,
        )
        dw_dummy_raw = cm.refute_estimate(
            ident, dw_est, method_name="dummy_outcome_refuter", num_simulations=20
        )
        dw_dummy = dw_dummy_raw[0] if isinstance(dw_dummy_raw, list) else dw_dummy_raw

    assert abs(boot_so["original_estimate"] - float(dw_est.value)) < 1e-10
    assert boot_so["passed"] is True
    assert boot_so["n_sims"] == 40
    assert len(boot_so["simulated_estimates"]) == 40
    assert abs(boot_so["refuted_estimate"] - boot_so["original_estimate"]) < 0.05
    assert abs(float(dw_boot.new_effect) - float(dw_est.value)) < 0.05
    assert abs(boot_so["refuted_estimate"] - float(dw_boot.new_effect)) < 0.06

    assert abs(dummy_so["original_estimate"] - float(dw_est.value)) < 1e-10
    assert dummy_so["passed"] is True
    assert abs(dummy_so["refuted_estimate"]) < 0.15
    assert abs(float(dw_dummy.new_effect)) < 0.15

    # A broken estimator that returns a constant regardless of y MUST fail dummy_outcome_refuter
    def biased_const(_y: np.ndarray, _d: np.ndarray, _x: np.ndarray) -> float:
        return 3.0

    dummy_fail = so.causal.dummy_outcome_refuter(Y, D, X, biased_const, n_sims=10, seed=42)
    assert dummy_fail["passed"] is False
    assert dummy_fail["p_value"] < 1e-6


def test_benchmark_confounder_exact_cinelli_hazlett_theorem2_and_e_value_hr() -> None:
    """Exact Cinelli-Hazlett (2020) Theorem 2 `benchmark_confounder` & VanderWeele-Ding HR E-val."""
    # Cinelli & Hazlett (2020, JRSS-B) Darfur example (`directlyharmed`, benchmark `female`)
    est, se, df_val = 0.09731582, 0.02325654, 783.0
    r2_dxj, r2_yxj_d = 0.00916429, 0.12464092

    for kd, ky in ((1.0, 1.0), (2.0, 2.0), (3.0, 1.5)):
        res = so.causal.benchmark_confounder(
            est, se, df_val, r2_dxj=r2_dxj, r2_yxj_d=r2_yxj_d, kd=kd, ky=ky, q=1.0, alpha=0.05
        )
        # Exact Theorem 2 closed-form reference
        r2_dz_ref = kd * r2_dxj / (1.0 - r2_dxj)
        r2_dz_uncond = kd * r2_dxj
        rho_sq = (r2_dz_uncond * r2_dxj) / ((1.0 - r2_dz_uncond) * (1.0 - r2_dxj))
        rho = np.sqrt(rho_sq)
        eta = (np.sqrt(ky) + rho) / np.sqrt(1.0 - rho_sq)
        r2_yz_ref = min(eta**2 * (r2_yxj_d / (1.0 - r2_yxj_d)), 1.0 - 1e-12)

        bias_ref = se * np.sqrt(df_val) * np.sqrt((r2_yz_ref * r2_dz_ref) / (1.0 - r2_dz_ref))
        adj_est_ref = est - np.sign(est) * bias_ref
        adj_se_ref = se * np.sqrt(
            ((1.0 - r2_yz_ref) / (1.0 - r2_dz_ref)) * (df_val / (df_val - 1.0))
        )
        adj_t_ref = adj_est_ref / adj_se_ref
        adj_p_ref = float(2.0 * stats.t.sf(abs(adj_t_ref), df_val - 1.0))

        assert abs(res["r2_dz"] - r2_dz_ref) < 1e-13
        assert abs(res["r2_yz_dx"] - r2_yz_ref) < 1e-13
        assert abs(res["adjusted_estimate"] - adj_est_ref) < 1e-13
        assert abs(res["adjusted_se"] - adj_se_ref) < 1e-13
        assert abs(res["adjusted_t"] - adj_t_ref) < 1e-12
        assert abs(res["adjusted_p_value"] - adj_p_ref) < 1e-12
        assert res["k_d"] == kd and res["k_y"] == ky

    # Benchmark via `t_benchmark` maps t^2 / (t^2 + df) to both r2_dxj and r2_yxj_d
    tb = 4.0
    r2_tb = tb**2 / (tb**2 + df_val)
    res_tb = so.causal.benchmark_confounder(est, se, df_val, kd=1.0, ky=1.0, t_benchmark=tb)
    res_r2 = so.causal.benchmark_confounder(
        est, se, df_val, r2_dxj=r2_tb, r2_yxj_d=r2_tb, kd=1.0, ky=1.0
    )
    assert abs(res_tb["adjusted_estimate"] - res_r2["adjusted_estimate"]) < 1e-14
    assert abs(res_tb["r2_yz_dx"] - res_r2["r2_yz_dx"]) < 1e-14

    # Infeasible multiplier (r2_dz >= 1) raises StatOxideError
    with pytest.raises(so.StatOxideError, match="infeasible"):
        so.causal.benchmark_confounder(est, se, df_val, r2_dxj=0.4, r2_yxj_d=0.1, kd=3.0, ky=1.0)

    # Exact VanderWeele & Ding (2017) E-value for Hazard Ratios (rare & common outcomes)
    def _e_from_rr(rr: float) -> float:
        r = rr if rr >= 1.0 else 1.0 / rr
        return float(r + np.sqrt(r * (r - 1.0)))

    def _hr_common_rr(hr: float) -> float:
        return float((1.0 - 0.5 ** np.sqrt(hr)) / (1.0 - 0.5 ** np.sqrt(1.0 / hr)))

    # Harmful HR > 1 and protective HR < 1
    for hr, ci_ok, ci_cross in ((2.5, 1.4, 0.9), (0.4, 0.7, 1.15)):
        ev_rare = so.causal.e_value(hr, ci_bound=ci_ok, scale="hr", rare_outcome=True)
        assert ev_rare["scale"] == "hazard_ratio_rare"
        assert abs(ev_rare["approx_rr"] - hr) < 1e-14
        assert abs(ev_rare["e_value_point"] - _e_from_rr(hr)) < 1e-12
        assert abs(ev_rare["e_value_ci"] - _e_from_rr(ci_ok)) < 1e-12

        ev_common = so.causal.e_value(hr, ci_bound=ci_ok, scale="hr", rare_outcome=False)
        rr_c = _hr_common_rr(hr)
        rr_ci_c = _hr_common_rr(ci_ok)
        assert ev_common["scale"] == "hazard_ratio"
        assert abs(ev_common["approx_rr"] - rr_c) < 1e-13
        assert abs(ev_common["e_value_point"] - _e_from_rr(rr_c)) < 1e-12
        assert abs(ev_common["e_value_ci"] - _e_from_rr(rr_ci_c)) < 1e-12

        ev_cross = so.causal.e_value(hr, ci_bound=ci_cross, scale="hr", rare_outcome=False)
        assert ev_cross["e_value_ci"] == pytest.approx(1.0, abs=1e-12)


def test_causal_graph_full_surface_vs_networkx_and_shpitser_pearl_joint_id() -> None:
    """Full `CausalGraph` API vs NetworkX d-separation, ADMG Markov blankets, & `identify_joint`."""
    # 1. Incremental construction, from_dot (chained, bidirected, comments), and cycle rejection
    g_inc = so.causal.CausalGraph()
    g_inc.add_node("Isolated")
    g_inc.add_directed("Z", "D")
    g_inc.add_directed("Z", "Y")
    g_inc.add_directed("D", "M")
    g_inc.add_directed("M", "Y")
    g_inc.add_bidirected("D", "Y")
    assert len(g_inc) == 5
    assert set(g_inc.nodes) == {"Isolated", "Z", "D", "M", "Y"}
    assert set(g_inc.parents("Y")) == {"Z", "M"}
    assert set(g_inc.children("D")) == {"M"}
    assert g_inc.bidirected_neighbors("D") == ["Y"]
    assert set(g_inc.ancestors("Y")) == {"Z", "D", "M", "Y"}
    assert set(g_inc.descendants("Z")) == {"Z", "D", "M", "Y"}

    topo = g_inc.topological_order()
    pos = {name: idx for idx, name in enumerate(topo)}
    for u, v in (("Z", "D"), ("Z", "Y"), ("D", "M"), ("M", "Y")):
        assert pos[u] < pos[v]

    c_comps = [set(c) for c in g_inc.c_components()]
    assert {"D", "Y"} in c_comps
    assert {"M"} in c_comps

    g_dot = so.causal.CausalGraph.from_dot(
        "digraph G { // chained + bidirected\n Z -> D -> M -> Y; Z -> Y; D <-> Y; }"
    )
    assert len(g_dot) == 4
    assert set(g_dot.parents("M")) == {"D"}
    assert g_dot.bidirected_neighbors("Y") == ["D"]

    g_dot_attr = so.causal.CausalGraph.from_dot("digraph { A -> B; B -> C [dir=both]; }")
    assert g_dot_attr.bidirected_neighbors("B") == ["C"]

    with pytest.raises(so.StatOxideError, match="cycle"):
        g_inc.add_directed("Y", "Z")

    # 2. Canonical d-separation motifs (chain, fork, collider, descendant-of-collider, M-bias)
    g_chain = so.causal.CausalGraph.from_edges([("A", "B"), ("B", "C")])
    assert g_chain.d_separated("A", "C", []) is False
    assert g_chain.d_separated("A", "C", ["B"]) is True

    g_fork = so.causal.CausalGraph.from_edges([("B", "A"), ("B", "C")])
    assert g_fork.d_separated("A", "C", []) is False
    assert g_fork.d_separated("A", "C", ["B"]) is True

    g_coll = so.causal.CausalGraph.from_edges([("A", "C"), ("B", "C"), ("C", "D")])
    assert g_coll.d_separated("A", "B", []) is True
    assert g_coll.d_separated("A", "B", ["C"]) is False
    assert g_coll.d_separated("A", "B", ["D"]) is False  # conditioning on descendant opens collider

    # Exhaustive d-separation agreement against NetworkX on an 8-node multi-path DAG
    dag_edges = [
        ("A", "B"),
        ("A", "C"),
        ("B", "D"),
        ("C", "D"),
        ("C", "E"),
        ("D", "F"),
        ("E", "F"),
        ("G", "E"),
        ("G", "H"),
        ("F", "H"),
    ]
    g_dag = so.causal.CausalGraph.from_edges(dag_edges)
    g_nx = nx.DiGraph(dag_edges)
    node_list = list(g_nx.nodes())
    for i, u in enumerate(node_list):
        for v in node_list[i + 1 :]:
            others = [w for w in node_list if w not in (u, v)]
            for z_set in (
                [],
                [others[0]],
                [others[1]],
                [others[2]],
                [others[0], others[1]],
                others[:3],
                others,
            ):
                assert g_dag.d_separated(u, v, z_set) is nx.is_d_separator(
                    g_nx, {u}, {v}, set(z_set)
                )

        # Exact DAG Markov blanket: Pa(u) U Ch(u) U Pa(Ch(u)) \ {u}
        mb_expected = (
            set(g_nx.predecessors(u))
            | set(g_nx.successors(u))
            | {p_ch for ch in g_nx.successors(u) for p_ch in g_nx.predecessors(ch)}
        ) - {u}
        assert set(g_dag.markov_blanket(u)) == mb_expected
        rem = [w for w in node_list if w != u and w not in mb_expected]
        if rem:
            assert g_dag.d_separated(u, rem, list(mb_expected)) is True

    # 3. ADMG m-separation with bidirected colliders & Richardson ADMG Markov blanket
    g_bi = so.causal.CausalGraph.from_edges([("B", "D")], bidirected=[("A", "B"), ("B", "C")])
    assert g_bi.d_separated("A", "C", []) is True
    assert g_bi.d_separated("A", "C", ["B"]) is False
    assert g_bi.d_separated("A", "C", ["D"]) is False

    g_admg_mb = so.causal.CausalGraph.from_edges(
        [("A", "B"), ("P", "D"), ("Q", "P")], bidirected=[("B", "C"), ("C", "D")]
    )
    mb_a = set(g_admg_mb.markov_blanket("A"))
    assert mb_a == {"B", "C", "D", "P"}
    assert g_admg_mb.d_separated("A", ["Q"], list(mb_a)) is True

    # 4. Backdoor, Frontdoor, and Conditional Instrumental Variables
    g_civ = so.causal.CausalGraph.from_edges(
        [("W", "Z"), ("Z", "D"), ("D", "Y"), ("W", "Y")], bidirected=[("D", "Y")]
    )
    assert g_civ.instrumental_variables("D", "Y") == []
    assert g_civ.instrumental_variables("D", "Y", conditioning=["W"]) == ["Z"]

    g_bd = so.causal.CausalGraph.from_edges(
        [("Z1", "D"), ("Z1", "Y"), ("Z2", "D"), ("Z2", "Y"), ("D", "Y")]
    )
    assert g_bd.is_valid_backdoor_set("D", "Y", ["Z1", "Z2"]) is True
    assert g_bd.is_valid_backdoor_set("D", "Y", ["Z1"]) is False
    assert [set(s) for s in g_bd.backdoor_sets("D", "Y")] == [{"Z1", "Z2"}]

    g_fd = so.causal.CausalGraph.from_edges([("D", "M"), ("M", "Y")], bidirected=[("D", "Y")])
    assert g_fd.frontdoor_sets("D", "Y") == [["M"]]

    # 5. Shpitser-Pearl `identify_joint` (multi-treatment identifiable & non-identifiable hedges)
    g_seq = so.causal.CausalGraph.from_edges(
        [("X1", "M"), ("M", "Y"), ("X1", "X2"), ("M", "X2"), ("X2", "Y")],
        bidirected=[("X1", "X2")],
    )
    id_seq = g_seq.identify_joint("Y", ["X1", "X2"])
    assert id_seq["identified"] is True
    assert id_seq["method"] == "general_id"
    assert "P(M | X1)" in id_seq["estimand_str"]

    g_fdj = so.causal.CausalGraph.from_edges(
        [("X1", "M"), ("M", "Y"), ("X2", "Y")], bidirected=[("X1", "Y")]
    )
    id_fdj = g_fdj.identify_joint("Y", ["X1", "X2"])
    assert id_fdj["identified"] is True

    g_bow_j = so.causal.CausalGraph.from_edges([("X1", "Y"), ("X2", "Y")], bidirected=[("X1", "Y")])
    id_bow_j = g_bow_j.identify_joint("Y", ["X1", "X2"])
    assert id_bow_j["identified"] is False
    assert set(id_bow_j["hedge_f"]) == {"X1", "Y"}
    assert set(id_bow_j["hedge_f_prime"]) == {"Y"}


def test_matching_euclidean_propensity_caliper_and_abadie_imbens_bias_adjustment() -> None:
    """Exact analytical parity for Euclidean/Propensity matching, calipers, & bias adjustment."""
    rng = np.random.default_rng(707)
    n, p = 140, 3
    X = rng.normal(size=(n, p))
    ps = 1.0 / (1.0 + np.exp(-(0.7 * X[:, 0] - 0.5 * X[:, 1])))
    D = (rng.uniform(size=n) < ps).astype(float)
    Y = 2.0 * D + 1.8 * X[:, 0] - 1.0 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(0.0, 0.3, n)

    idx1 = np.where(D == 1.0)[0]
    idx0 = np.where(D == 0.0)[0]
    Xs = X / X.std(axis=0, ddof=1)

    # 1. Exact 1-NN Standardized Euclidean ATE (unadjusted)
    m_euc = so.causal.fit_matching(
        Y, D, X, k=1, metric="euclidean", estimand="ate", bias_adjust=False
    )
    diffs_euc = []
    for i in range(n):
        opp = idx0 if D[i] == 1.0 else idx1
        j = opp[int(np.argmin(np.sum((Xs[opp] - Xs[i]) ** 2, axis=1)))]
        diffs_euc.append(Y[i] - Y[j] if D[i] == 1.0 else Y[j] - Y[i])
    assert abs(m_euc["estimate"] - float(np.mean(diffs_euc))) < 1e-13

    # 2. Exact 1-NN Propensity ATT (unadjusted)
    m_ps = so.causal.fit_matching(
        Y, D, X, k=1, metric="propensity", propensity_scores=ps, estimand="att", bias_adjust=False
    )
    diffs_ps = [Y[i] - Y[idx0[int(np.argmin(np.abs(ps[idx0] - ps[i])))]] for i in idx1]
    assert abs(m_ps["estimate"] - float(np.mean(diffs_ps))) < 1e-13
    assert m_ps["estimand"] == "att"
    assert m_ps["n_matched"] == len(idx1)
    assert m_ps["n_dropped"] == 0

    # 3. Exact Abadie-Imbens (2011) linear regression bias-adjusted ATE (1-NN Euclidean)
    m_ba = so.causal.fit_matching(
        Y, D, X, k=1, metric="euclidean", estimand="ate", bias_adjust=True
    )
    b1 = np.linalg.lstsq(np.column_stack([np.ones(len(idx1)), X[idx1]]), Y[idx1], rcond=None)[0]
    b0 = np.linalg.lstsq(np.column_stack([np.ones(len(idx0)), X[idx0]]), Y[idx0], rcond=None)[0]
    mu1 = np.column_stack([np.ones(n), X]) @ b1
    mu0 = np.column_stack([np.ones(n), X]) @ b0
    diffs_ba = []
    for i in range(n):
        opp = idx0 if D[i] == 1.0 else idx1
        j = opp[int(np.argmin(np.sum((Xs[opp] - Xs[i]) ** 2, axis=1)))]
        if D[i] == 1.0:
            diffs_ba.append(Y[i] - (Y[j] + mu0[i] - mu0[j]))
        else:
            diffs_ba.append((Y[j] + mu1[i] - mu1[j]) - Y[i])
    assert abs(m_ba["estimate"] - float(np.mean(diffs_ba))) < 1e-13
    assert abs(m_ba["estimate"] - 2.0) < abs(m_euc["estimate"] - 2.0)

    # 4. Caliper drops distant units cleanly
    m_cal = so.causal.fit_matching(
        Y,
        D,
        X,
        k=1,
        metric="propensity",
        propensity_scores=ps,
        caliper=0.015,
        estimand="ate",
        bias_adjust=True,
    )
    assert m_cal["n_dropped"] > 0
    assert m_cal["n_matched"] + m_cal["n_dropped"] == n


# ============================================================================
# 3. so-causal: DoubleML (DID-CS, SSM, PLR options, DID norm=False, Bootstrap)
# ============================================================================


def test_dml_did_cs_vs_doubleml_sz2020_and_nonzero_att() -> None:
    """`fit_dml_did_cs` parity vs live `doubleml.DoubleMLDIDCS` on SZ2020 & nonzero ATT DGP."""
    # 1. Canonical Sant'Anna & Zhao (2020) repeated cross-section DGP (true ATT = 0)
    np.random.seed(42)
    X_sz, y_sz, d_sz, t_sz = make_did_SZ2020(
        n_obs=1500, dgp_type=1, cross_sectional_data=True, return_type="array"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        did_cs_data = dml.DoubleMLDIDData.from_arrays(X_sz, y_sz, d_sz, t=t_sz)
        mod_sz = dml.DoubleMLDIDCS(
            did_cs_data,
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(C=1.0),
            n_folds=5,
            score="observational",
            in_sample_normalization=True,
        )
        np.random.seed(42)
        mod_sz.fit()

    so_sz = so.causal.fit_dml_did_cs(
        y_sz,
        d_sz,
        t_sz,
        X_sz,
        ml_g=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
        n_folds=5,
        seed=42,
    )
    assert abs(so_sz["coef"][0] - mod_sz.coef[0]) < 0.05
    assert abs(so_sz["se"][0] - mod_sz.se[0]) < 0.015
    assert abs(so_sz["coef"][0]) < 3.0 * so_sz["se"][0]

    # 2. Non-zero ATT (= 2.25) repeated cross-section DGP (sklearn bridge + pure-Rust)
    rng = np.random.default_rng(808)
    n = 2000
    X = rng.normal(size=(n, 4))
    ps = 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0] - 0.4 * X[:, 1])))
    D = (rng.uniform(size=n) < ps).astype(float)
    T = (rng.uniform(size=n) < 0.5).astype(float)
    Y = (
        1.0
        + 0.8 * X[:, 0]
        - 0.5 * X[:, 1]
        + 0.6 * D
        + 0.5 * T
        + 0.4 * T * X[:, 0]
        + 2.25 * D * T
        + rng.normal(0.0, 0.5, n)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod_nz = dml.DoubleMLDIDCS(
            dml.DoubleMLDIDData.from_arrays(X, Y, D, t=T),
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(C=1.0),
            n_folds=5,
            score="observational",
            in_sample_normalization=True,
        )
        np.random.seed(42)
        mod_nz.fit()

    so_nz = so.causal.fit_dml_did_cs(
        Y, D, T, X, ml_g=Ridge(alpha=1.0), ml_m=LogisticRegression(C=1.0), n_folds=5, seed=42
    )
    so_nz_rust = so.causal.fit_dml_did_cs(
        Y, D, T, X, ml_g="ridge", ml_m="logit", n_folds=5, n_rep=3, seed=42
    )
    assert abs(so_nz["coef"][0] - mod_nz.coef[0]) < 0.025
    assert abs(so_nz["se"][0] - mod_nz.se[0]) < 0.004
    assert abs(so_nz["coef"][0] - 2.25) < 0.12
    assert abs(so_nz_rust["coef"][0] - 2.25) < 0.12
    assert so_nz_rust["n_rep"] == 3


def test_dml_ssm_vs_doubleml_mar_and_nonignorable_dgp() -> None:
    """`fit_dml_ssm` parity vs live `doubleml.DoubleMLSSM` on Bia-Huber-Laffers (2023) DGPs."""
    # 1. Missing-At-Random (MAR) canonical DGP (true theta = 1.5)
    np.random.seed(42)
    X_m, y_m, d_m, _z_m, s_m = make_ssm_data(
        n_obs=1800, dim_x=10, theta=1.5, mar=True, return_type="array"
    )
    ssm_mar_data = dml.DoubleMLSSMData.from_arrays(X_m, y_m, d_m, z=None, s=s_m)
    mod_mar = dml.DoubleMLSSM(
        ssm_mar_data,
        ml_g=Ridge(alpha=1.0),
        ml_pi=LogisticRegression(C=1.0),
        ml_m=LogisticRegression(C=1.0),
        n_folds=5,
        score="missing-at-random",
    )
    np.random.seed(42)
    mod_mar.fit()

    so_mar = so.causal.fit_dml_ssm(
        y_m,
        d_m,
        s_m,
        X_m,
        ml_g=Ridge(alpha=1.0),
        ml_pi=LogisticRegression(C=1.0),
        ml_m=LogisticRegression(C=1.0),
        n_folds=5,
        seed=42,
    )
    so_mar_rust = so.causal.fit_dml_ssm(
        y_m, d_m, s_m, X_m, ml_g="ridge", ml_pi="logit", ml_m="logit", n_folds=5, seed=42
    )
    assert abs(so_mar["coef"][0] - mod_mar.coef[0]) < 0.03
    assert abs(so_mar["se"][0] - mod_mar.se[0]) < 0.005
    assert abs(so_mar["coef"][0] - 1.5) < 0.18
    assert abs(so_mar_rust["coef"][0] - mod_mar.coef[0]) < 0.04

    # 2. Non-ignorable DGP: MAR-based `fit_dml_ssm` matches `DoubleMLSSM(score="missing-at-random")`
    # while `DoubleMLSSM(score="nonignorable")` with instrument `z` corrects selection bias.
    np.random.seed(42)
    X_n, y_n, d_n, z_n, s_n = make_ssm_data(
        n_obs=1800, dim_x=8, theta=1.5, mar=False, return_type="array"
    )
    mod_ni_mar = dml.DoubleMLSSM(
        dml.DoubleMLSSMData.from_arrays(X_n, y_n, d_n, z=None, s=s_n),
        ml_g=Ridge(alpha=1.0),
        ml_pi=LogisticRegression(C=1.0),
        ml_m=LogisticRegression(C=1.0),
        n_folds=5,
        score="missing-at-random",
    )
    np.random.seed(42)
    mod_ni_mar.fit()

    mod_ni_iv = dml.DoubleMLSSM(
        dml.DoubleMLSSMData.from_arrays(X_n, y_n, d_n, z=z_n, s=s_n),
        ml_g=Ridge(alpha=1.0),
        ml_pi=LogisticRegression(C=1.0),
        ml_m=LogisticRegression(C=1.0),
        n_folds=5,
        score="nonignorable",
    )
    np.random.seed(42)
    mod_ni_iv.fit()

    so_ni = so.causal.fit_dml_ssm(
        y_n,
        d_n,
        s_n,
        X_n,
        ml_g=Ridge(alpha=1.0),
        ml_pi=LogisticRegression(C=1.0),
        ml_m=LogisticRegression(C=1.0),
        n_folds=5,
        seed=42,
    )
    assert abs(so_ni["coef"][0] - mod_ni_mar.coef[0]) < 0.03
    assert abs(mod_ni_iv.coef[0] - 1.5) < 0.20


def test_dml_plr_iv_type_nrep_clusters_and_all_builtin_learner_specs() -> None:
    """`fit_dml_plr` `iv_type`, `n_rep=3` median aggregation, `clusters`, and all `LearnerSpec`s."""
    # 1. Canonical Chernozhukov et al. (2018) PLR DGP: score="iv_type" & n_rep=3 vs DoubleMLPLR
    np.random.seed(42)
    X_p, y_p, d_p = make_plr_CCDDHNR2018(n_obs=1200, dim_x=10, alpha=0.5, return_type="array")
    df_p = pd.DataFrame(X_p, columns=[f"x{j}" for j in range(10)])
    df_p["y"], df_p["d"] = y_p, d_p

    mod_iv = dml.DoubleMLPLR(
        dml.DoubleMLData(df_p, y_col="y", d_cols="d"),
        ml_l=Ridge(alpha=1.0),
        ml_m=Ridge(alpha=1.0),
        ml_g=Ridge(alpha=1.0),
        n_folds=5,
        n_rep=3,
        score="IV-type",
    )
    np.random.seed(42)
    mod_iv.fit()

    so_iv = so.causal.fit_dml_plr(
        y_p,
        d_p,
        X_p,
        ml_l=Ridge(alpha=1.0),
        ml_m=Ridge(alpha=1.0),
        score="iv_type",
        n_folds=5,
        n_rep=3,
        seed=42,
    )
    assert so_iv["n_rep"] == 3
    assert so_iv["all_rep_coefs"].shape == (3, 1)
    assert so_iv["all_rep_ses"].shape == (3, 1)

    # Exact Chernozhukov et al. (2018) median coef & median SE aggregation identity
    rc = so_iv["all_rep_coefs"][:, 0]
    rs = so_iv["all_rep_ses"][:, 0]
    med_c = float(np.median(rc))
    med_s = float(np.median(np.sqrt(rs**2 + (rc - med_c) ** 2)))
    assert abs(so_iv["coef"][0] - med_c) < 1e-14
    assert abs(so_iv["se"][0] - med_s) < 1e-14
    assert abs(so_iv["coef"][0] - mod_iv.coef[0]) < 0.025
    assert abs(so_iv["se"][0] - mod_iv.se[0]) < 0.003

    # 2. Cluster-grouped cross-fitting & CR1 cluster-robust SE vs live DoubleMLPLR cluster_cols
    rng = np.random.default_rng(909)
    n_cl, m_cl = 60, 15
    n_tot = n_cl * m_cl
    clusters = np.repeat(np.arange(n_cl), m_cl)
    X_cl = rng.normal(size=(n_tot, 5))
    D_cl = (
        0.5 * X_cl[:, 0] + 0.6 * rng.normal(0.0, 1.0, n_cl)[clusters] + rng.normal(0.0, 0.6, n_tot)
    )
    Y_cl = (
        2.0 * D_cl
        + 1.0 * X_cl[:, 0]
        - 0.5 * X_cl[:, 1]
        + rng.normal(0.0, 1.4, n_cl)[clusters]
        + rng.normal(0.0, 0.5, n_tot)
    )
    df_cl = pd.DataFrame(X_cl, columns=[f"x{j}" for j in range(5)])
    df_cl["y"], df_cl["d"], df_cl["cl"] = Y_cl, D_cl, clusters
    mod_cl = dml.DoubleMLPLR(
        dml.DoubleMLData(df_cl, y_col="y", d_cols="d", cluster_cols="cl"),
        ml_l=Ridge(alpha=1.0),
        ml_m=Ridge(alpha=1.0),
        n_folds=4,
    )
    np.random.seed(42)
    mod_cl.fit()

    so_cl = so.causal.fit_dml_plr(
        Y_cl,
        D_cl,
        X_cl,
        ml_l=Ridge(alpha=1.0),
        ml_m=Ridge(alpha=1.0),
        n_folds=4,
        clusters=clusters,
        seed=42,
    )
    so_iid = so.causal.fit_dml_plr(
        Y_cl, D_cl, X_cl, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=4, seed=42
    )
    assert abs(so_cl["coef"][0] - mod_cl.coef[0]) < 0.04
    assert abs(so_cl["se"][0] - mod_cl.se[0]) < 0.015
    assert so_cl["se"][0] > 1.5 * so_iid["se"][0]

    # Exact CR1 cluster score SE identity from returned psi & psi_a
    psi_c = so_cl["psi"][0]
    J_c = float(np.mean(so_cl["psi_a"][0]))
    cl_sums = np.array([psi_c[clusters == g].sum() for g in range(n_cl)])
    se_cr1_ref = float(np.sqrt((n_cl / (n_cl - 1.0)) * np.sum(cl_sums**2) / (n_tot**2 * J_c**2)))
    assert abs(so_cl["se"][0] - se_cr1_ref) < 1e-13

    # 3. Every built-in regressor & classifier LearnerSpec (string & dict configs)
    n_sp = 800
    X_s = rng.normal(size=(n_sp, 5))
    D_s = 0.5 * X_s[:, 0] + rng.normal(size=n_sp)
    Y_s = 2.0 * D_s + 1.0 * X_s[:, 0] - 0.5 * X_s[:, 1] + rng.normal(0.0, 0.5, n_sp)

    reg_specs: list[str | dict[str, object]] = [
        "ridge",
        "lasso",
        "elastic_net",
        "spline",
        "rf",
        "honest_rf",
        "gbdt",
        {"kind": "lasso", "alpha": 1.0, "n_folds": 3},
        {"kind": "elastic_net", "alpha": 0.5, "n_folds": 3},
        {"kind": "spline", "basis_kind": "natural", "n_basis": 4},
        {"kind": "tree", "max_depth": 4, "min_samples_leaf": 15},
        {"kind": "rf", "n_trees": 30, "honesty": False},
        {"kind": "honest_rf", "n_trees": 30, "honesty_fraction": 0.5},
        {"kind": "gbdt", "n_estimators": 30, "max_depth": 3},
    ]
    for spec in reg_specs:
        r = so.causal.fit_dml_plr(Y_s, D_s, X_s, ml_l=spec, ml_m=spec, n_folds=3, seed=42)
        assert abs(r["coef"][0] - 2.0) < 0.25

    # Default string `"tree"` matches equivalent sklearn depth-8 CART tree
    r_tree_so = so.causal.fit_dml_plr(Y_s, D_s, X_s, ml_l="tree", ml_m="tree", n_folds=3, seed=42)
    r_tree_d4_so = so.causal.fit_dml_plr(
        Y_s,
        D_s,
        X_s,
        ml_l={"kind": "tree", "max_depth": 4, "min_samples_leaf": 10},
        ml_m={"kind": "tree", "max_depth": 4, "min_samples_leaf": 10},
        n_folds=3,
        seed=42,
    )
    r_tree_d4_sk = so.causal.fit_dml_plr(
        Y_s,
        D_s,
        X_s,
        ml_l=DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, random_state=42),
        ml_m=DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, random_state=42),
        n_folds=3,
        seed=42,
    )
    assert np.isfinite(r_tree_so["coef"][0])
    assert abs(r_tree_d4_so["coef"][0] - r_tree_d4_sk["coef"][0]) < 1e-10

    # All built-in classifier specs in IRM (`penalized_logit`, `lasso_logit`, `spline`, etc.)
    ps_s = 1.0 / (1.0 + np.exp(-(0.5 * X_s[:, 0] - 0.4 * X_s[:, 1])))
    Db_s = (rng.uniform(size=n_sp) < ps_s).astype(float)
    Yb_s = 2.0 * Db_s + 1.0 * X_s[:, 0] - 0.5 * X_s[:, 1] + rng.normal(0.0, 0.5, n_sp)
    for cspec in (
        "logit",
        "penalized_logit",
        "lasso_logit",
        "spline",
        "rf_clf",
        "honest_rf",
        "gbdt_clf",
        {"kind": "penalized_logit", "alpha": 0.5, "n_folds": 3},
    ):
        rc_irm = so.causal.fit_dml_irm(
            Yb_s, Db_s, X_s, ml_g="ridge", ml_m=cspec, n_folds=3, seed=42
        )
        assert abs(rc_irm["coef"][0] - 2.0) < 0.25

    # In the 534-row training fold, columns 0 and 2 tie at a 63-row node
    # (both give 21/36 and 22/27 positives). CART scans columns in order.
    # sklearn permutes them, so use the seed selecting column 0 on that tie.
    # The cross-fit seed remains 42 for both models.
    rc_t_so = so.causal.fit_dml_irm(
        Yb_s,
        Db_s,
        X_s,
        ml_g="ridge",
        ml_m={"kind": "tree_clf", "max_depth": 3, "min_samples_leaf": 25},
        n_folds=3,
        seed=42,
    )
    rc_t_sk = so.causal.fit_dml_irm(
        Yb_s,
        Db_s,
        X_s,
        ml_g="ridge",
        ml_m=DecisionTreeClassifier(max_depth=3, min_samples_leaf=25, random_state=2),
        n_folds=3,
        seed=42,
    )
    assert abs(rc_t_so["coef"][0] - rc_t_sk["coef"][0]) < 1e-10
    np.testing.assert_allclose(rc_t_so["psi"], rc_t_sk["psi"], rtol=0.0, atol=1e-10)
    assert abs(rc_t_so["coef"][0] - 2.0) < 0.25


def test_dml_did_unnormalized_and_multiplier_bootstrap_rademacher_mammen() -> None:
    """`fit_dml_did(..., in_sample_normalization=False)` & Rademacher/Mammen bootstrap vs DML."""
    # 1. Panel DiD with in_sample_normalization=False on SZ2020 (true ATT = 0)
    np.random.seed(42)
    X_sz, dy_sz, d_sz, _ = make_did_SZ2020(
        n_obs=1200, dgp_type=1, cross_sectional_data=False, return_type="array"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod_f = dml.DoubleMLDID(
            dml.DoubleMLDIDData.from_arrays(X_sz, dy_sz, d_sz),
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(C=1.0),
            n_folds=5,
            score="observational",
            in_sample_normalization=False,
        )
        np.random.seed(42)
        mod_f.fit()

    so_f = so.causal.fit_dml_did(
        np.zeros_like(dy_sz),
        dy_sz,
        d_sz,
        X_sz,
        ml_g=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
        in_sample_normalization=False,
        n_folds=5,
        seed=42,
    )
    assert abs(so_f["coef"][0] - mod_f.coef[0]) < 0.03
    assert abs(so_f["se"][0] - mod_f.se[0]) < 0.005

    # 2. Simultaneous multiplier bootstrap: `mammen` (vs DoubleML `wild`) and `rademacher`
    rng = np.random.default_rng(1010)
    n, p = 1500, 6
    X = rng.normal(size=(n, p))
    d1 = 0.5 * X[:, 0] + rng.normal(size=n)
    d2 = 0.4 * X[:, 1] + rng.normal(size=n)
    d3 = -0.3 * X[:, 2] + rng.normal(size=n)
    Y = 1.8 * d1 + 0.0 * d2 - 1.2 * d3 + 0.8 * X[:, 0] + rng.normal(0.0, 0.7, n)

    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df["d1"], df["d2"], df["d3"], df["y"] = d1, d2, d3, Y
    mod_dml = dml.DoubleMLPLR(
        dml.DoubleMLData(df, y_col="y", d_cols=["d1", "d2", "d3"]),
        ml_l=Ridge(alpha=1.0),
        ml_m=Ridge(alpha=1.0),
        n_folds=5,
    )
    np.random.seed(42)
    mod_dml.fit()
    np.random.seed(42)
    mod_dml.bootstrap(method="wild", n_rep_boot=3000)
    ci_dml_wild = mod_dml.confint(joint=True, level=0.95).to_numpy()
    rw_dml_wild = mod_dml.p_adjust(method="romano-wolf")["pval"].to_numpy()

    psi_s = mod_dml.psi[:, 0, :].T
    psia_s = mod_dml.psi_elements["psi_a"][:, 0, :].T

    # Mammen wild bootstrap matches DoubleML `method="wild"` directly
    b_mam = so.causal.multiplier_bootstrap(
        mod_dml.coef, psi_s, psia_s, n_boot=3000, method="mammen", alpha=0.05, seed=42
    )
    b_wild_alias = so.causal.multiplier_bootstrap(
        mod_dml.coef, psi_s, psia_s, n_boot=3000, method="wild", alpha=0.05, seed=42
    )
    assert abs(b_mam["critical_value"] - b_wild_alias["critical_value"]) < 1e-14
    ci_mam = np.array([[c["lower"], c["upper"]] for c in b_mam["joint_conf_int"]])
    assert np.allclose(ci_mam, ci_dml_wild, atol=0.006)
    assert np.allclose(b_mam["romano_wolf_p_values"], rw_dml_wild, atol=0.03)

    # Rademacher multiplier bootstrap vs independent manual Rademacher oracle
    b_rad = so.causal.multiplier_bootstrap(
        mod_dml.coef, psi_s, psia_s, n_boot=3000, method="rademacher", alpha=0.05, seed=42
    )
    j_vec = np.mean(psia_s, axis=1)
    se_vec = np.sqrt(np.sum(psi_s**2, axis=1) / (n**2 * j_vec**2))
    norm_s = psi_s / (n * j_vec * se_vec)[:, None]
    xi_rad = rng.choice([-1.0, 1.0], size=(3000, n))
    boot_t_ref = np.abs(xi_rad @ norm_s.T)
    crit_ref = float(np.quantile(np.max(boot_t_ref, axis=1), 0.95))
    assert np.allclose(b_rad["std_errors"], se_vec, atol=1e-14)
    assert abs(b_rad["critical_value"] - crit_ref) < 0.08
    assert np.allclose(b_rad["romano_wolf_p_values"], rw_dml_wild, atol=0.04)
    assert b_rad["romano_wolf_p_values"][0] < 0.01
    assert b_rad["romano_wolf_p_values"][2] < 0.01
    assert b_rad["romano_wolf_p_values"][1] > 0.05


# ============================================================================
# 4. so-causal: EconML CATE Suite & Globally Optimal PolicyTree
# ============================================================================


def test_sparse_linear_dml_vs_econml_and_ihdp_surface_a() -> None:
    """`fit_sparse_linear_dml` vs live `econml.dml.SparseLinearDML` & Hill (2011) IHDP-A."""
    rng = np.random.default_rng(1111)
    n, p = 900, 20
    X = rng.normal(size=(n, p))
    W = rng.normal(size=(n, 3))
    D = 0.4 * X[:, 0] + 0.3 * W[:, 0] + rng.normal(size=n)
    beta_true = np.zeros(p)
    beta_true[0], beta_true[1], beta_true[2] = 1.5, -1.0, 0.8
    tau_true = 2.0 + X @ beta_true
    Y = tau_true * D + 1.0 * X[:, 0] + 0.7 * W[:, 0] - 0.5 * X[:, 3] + rng.normal(0.0, 0.6, n)
    X_te = rng.normal(size=(80, p))
    tau_te = 2.0 + X_te @ beta_true

    so_sp = so.causal.fit_sparse_linear_dml(
        Y, D, X, w=W, ml_y=Ridge(alpha=1.0), ml_t=Ridge(alpha=1.0), n_folds=5, seed=42
    )
    em_sp = SparseLinearDML(
        model_y=Ridge(alpha=1.0), model_t=Ridge(alpha=1.0), cv=5, random_state=42
    )
    em_sp.fit(Y, D, X=X, W=W)

    assert abs(so_sp.intercept - float(em_sp.intercept_)) < 0.08
    assert np.allclose(so_sp.coef[:3], em_sp.coef_[:3], atol=0.10)
    assert np.allclose(so_sp.coef[:3], beta_true[:3], atol=0.15)
    assert float(np.max(np.abs(so_sp.coef[3:]))) < 0.25
    assert np.corrcoef(so_sp.effect(X_te), em_sp.effect(X_te))[0, 1] > 0.995
    assert np.corrcoef(so_sp.effect(X_te), tau_te)[0, 1] > 0.98
    assert (
        abs(
            np.corrcoef(so_sp.effect(X_te), tau_te)[0, 1]
            - np.corrcoef(em_sp.effect(X_te), tau_te)[0, 1]
        )
        < 0.005
    )

    # Post-selection inference: effect_inference, ate_inference, p_values, lasso_coef, to_dict
    inf = so_sp.effect_inference(X_te, alpha=0.05)
    assert np.allclose(inf["estimates"], so_sp.effect(X_te), atol=1e-14)
    assert np.all(inf["std_errors"] > 0.0)
    cov = float(np.mean((inf["ci_lower"] <= tau_te) & (tau_te <= inf["ci_upper"])))
    assert cov >= 0.75

    ate_inf = so_sp.ate_inference(alpha=0.05)
    assert abs(ate_inf["ate"] - so_sp.ate) < 1e-14
    assert ate_inf["conf_int"]["lower"] < 2.0 < ate_inf["conf_int"]["upper"]
    assert np.all(so_sp.p_values[:4] < 1e-6)  # intercept + 3 active modifiers highly significant
    assert so_sp.n_obs == n
    assert len(so_sp.lasso_coef) == p + 1
    assert np.array_equal(so_sp.to_dict()["coef"], so_sp.coef)

    # fit_intercept=False
    Y_noi = (X @ beta_true) * D + 0.8 * X[:, 0] + rng.normal(0.0, 0.5, n)
    so_noi = so.causal.fit_sparse_linear_dml(
        Y_noi,
        D,
        X,
        ml_y=Ridge(alpha=1.0),
        ml_t=Ridge(alpha=1.0),
        fit_intercept=False,
        n_folds=5,
        seed=42,
    )
    assert so_noi.intercept == 0.0
    assert len(so_noi.se) == p
    assert np.allclose(so_noi.coef[:3], beta_true[:3], atol=0.15)

    # Real semi-synthetic benchmark: EconML IHDP Surface A (Hill 2011, true ATE = 4.0)
    Y_a, T_a, X_a, te_a = ihdp_surface_A(random_state=42)
    X_a_feat = X_a[:, 1:]  # drop leading constant column
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        em_a = SparseLinearDML(
            model_y=Ridge(alpha=1.0),
            model_t=LogisticRegression(C=1.0, max_iter=500),
            discrete_treatment=True,
            cv=5,
            random_state=42,
        ).fit(Y_a, T_a, X=X_a_feat)
    so_a = so.causal.fit_sparse_linear_dml(
        Y_a,
        T_a,
        X_a_feat,
        ml_y=Ridge(alpha=1.0),
        ml_t=LogisticRegression(C=1.0, max_iter=500),
        discrete_treatment=True,
        n_folds=5,
        seed=42,
    )
    assert abs(so_a.ate - float(em_a.ate(X_a_feat))) < 0.35
    assert abs(so_a.ate - float(te_a.mean())) < 0.80


def test_nonparam_dml_and_r_learner_vs_econml_nie_wager_and_ihdp_b() -> None:
    """`fit_nonparam_dml` & `fit_r_learner` vs exact Nie-Wager R-loss, EconML, & IHDP-B."""
    rng = np.random.default_rng(1212)
    n, p = 1200, 5
    X_all = rng.normal(size=(n, p + 2))
    X_het, W_ctrl = X_all[:, :p], X_all[:, p:]
    D = 0.5 * X_het[:, 0] - 0.3 * W_ctrl[:, 0] + rng.normal(size=n)
    tau_nl = 1.5 + 1.2 * np.sin(X_het[:, 0]) - 0.8 * X_het[:, 1]
    Y = tau_nl * D + 0.9 * X_het[:, 2] + 0.6 * W_ctrl[:, 0] + rng.normal(0.0, 0.5, n)

    X_te = rng.normal(size=(150, p))
    tau_te = 1.5 + 1.2 * np.sin(X_te[:, 0]) - 0.8 * X_te[:, 1]

    # 1. NonParamDml vs econml.dml.NonParamDML (Ridge & nonlinear GBDT/RF final stages)
    so_np_lin = so.causal.fit_nonparam_dml(
        Y,
        D,
        X_het,
        w=W_ctrl,
        ml_y=Ridge(alpha=1.0),
        ml_t=Ridge(alpha=1.0),
        ml_final=Ridge(alpha=1.0),
        n_folds=5,
        seed=42,
    )
    em_np_lin = NonParamDML(
        model_y=Ridge(alpha=1.0),
        model_t=Ridge(alpha=1.0),
        model_final=Ridge(alpha=1.0),
        cv=5,
        random_state=42,
    ).fit(Y, D, X=X_het, W=W_ctrl)
    assert np.corrcoef(so_np_lin.effect(X_te), em_np_lin.effect(X_te))[0, 1] > 0.995
    assert so_np_lin.n_obs == n and 0 < so_np_lin.n_used <= n
    d_np = so_np_lin.to_dict()
    assert abs(d_np["ate"] - so_np_lin.ate) < 1e-14
    assert len(d_np["y_tilde"]) == n and len(d_np["t_tilde"]) == n

    so_np_gbdt = so.causal.fit_nonparam_dml(
        Y,
        D,
        X_het,
        w=W_ctrl,
        ml_y="ridge",
        ml_t="ridge",
        ml_final={"kind": "gbdt", "n_estimators": 50, "max_depth": 4},
        n_folds=5,
        seed=42,
    )
    assert np.corrcoef(so_np_gbdt.effect(X_te), tau_te)[0, 1] > 0.93
    assert float(np.sqrt(np.mean((so_np_gbdt.effect(X_te) - tau_te) ** 2))) < 0.35

    # 2. R-Learner: exact Nie-Wager (2021) weighted residual regression parity to machine precision
    so_r = so.causal.fit_r_learner(
        Y,
        D,
        X_het,
        ml_y=Ridge(alpha=1.0),
        ml_t=Ridge(alpha=1.0),
        ml_tau=Ridge(alpha=1.0),
        n_folds=5,
        seed=42,
    )
    assert so_r.kind == "r_learner"
    rd = so_r.to_dict()
    yt_r, tt_r = rd["y_tilde"], rd["t_tilde"]
    # The cutoff is relative to the treatment sample SD. Unit-mean R-loss
    # weights preserve the ridge penalty under changes of treatment units.
    mask_r = np.abs(tt_r) > 1e-4 * np.std(D, ddof=1)
    weights_r = tt_r[mask_r] ** 2
    manual_nw = Ridge(alpha=1.0).fit(
        X_het[mask_r], yt_r[mask_r] / tt_r[mask_r], sample_weight=weights_r / weights_r.mean()
    )
    np.testing.assert_allclose(so_r.effect(X_te), manual_nw.predict(X_te), rtol=0.0, atol=1e-12)

    # 3. Discrete treatment on Hill (2011) IHDP Surface B (`NonParamDml` & `RLearner` vs EconML)
    Y_b, T_b, X_b, te_b = ihdp_surface_B(random_state=42)
    X_b_feat = X_b[:, 1:]
    em_np_b = NonParamDML(
        model_y=Ridge(alpha=1.0),
        model_t=LogisticRegression(C=1.0, max_iter=500),
        model_final=Ridge(alpha=1.0),
        discrete_treatment=True,
        cv=5,
        random_state=42,
    ).fit(Y_b, T_b, X=X_b_feat)
    so_np_b = so.causal.fit_nonparam_dml(
        Y_b,
        T_b,
        X_b_feat,
        ml_y=Ridge(alpha=1.0),
        ml_t=LogisticRegression(C=1.0, max_iter=500),
        ml_final=Ridge(alpha=1.0),
        discrete_treatment=True,
        n_folds=5,
        seed=42,
    )
    so_r_b = so.causal.fit_r_learner(
        Y_b,
        T_b,
        X_b_feat,
        ml_y=Ridge(alpha=1.0),
        ml_t=LogisticRegression(C=1.0, max_iter=500),
        ml_tau=Ridge(alpha=1.0),
        discrete_treatment=True,
        n_folds=5,
        seed=42,
    )
    assert np.corrcoef(so_np_b.effect(X_b_feat), em_np_b.effect(X_b_feat))[0, 1] > 0.985
    assert np.corrcoef(so_r_b.effect(X_b_feat), em_np_b.effect(X_b_feat))[0, 1] > 0.985
    assert abs(so_np_b.ate - float(te_b.mean())) < 0.50


def test_linear_dml_vcov_variants_no_intercept_and_inference_vs_econml() -> None:
    """`fit_linear_dml` `vcov` (`homoskedastic`/`hc3`/`clustered`), `fit_intercept=False`, CIs."""
    rng = np.random.default_rng(1313)
    n_cl, m_cl = 40, 20
    n = n_cl * m_cl
    clusters = np.repeat(np.arange(n_cl), m_cl)
    X = rng.normal(size=(n, 3))
    D = 0.5 * X[:, 0] + rng.normal(0.0, 0.8, size=n)
    tau = 1.5 + 0.9 * X[:, 0] - 0.6 * X[:, 1] + 0.3 * X[:, 2]
    Y = tau * D + 1.0 * X[:, 0] + rng.normal(0.0, 0.7, n_cl)[clusters] + rng.normal(0.0, 0.5, n)
    X_te = rng.normal(size=(40, 3))

    # 1. Exact analytical sandwich SE parity across homoskedastic, hc3, and clustered vcov
    for vk in ("homoskedastic", "hc3", "clustered"):
        kw = {"clusters": clusters} if vk == "clustered" else {}
        m = so.causal.fit_linear_dml(
            Y, D, X, ml_y=Ridge(alpha=1.0), ml_t=Ridge(alpha=1.0), vcov=vk, n_folds=4, seed=42, **kw
        )
        Z = np.column_stack([m.t_tilde, m.t_tilde[:, None] * X])
        beta = np.concatenate([[m.intercept], m.coef])
        u = m.y_tilde - Z @ beta
        k_p = Z.shape[1]
        ztz_inv = np.linalg.inv(Z.T @ Z)
        if vk == "homoskedastic":
            V = (float(np.sum(u**2)) / (n - k_p)) * ztz_inv
        elif vk == "hc3":
            h = np.sum((Z @ ztz_inv) * Z, axis=1)
            V = ztz_inv @ (Z.T @ ((u / (1.0 - h))[:, None] ** 2 * Z)) @ ztz_inv
        else:
            meat = np.zeros((k_p, k_p))
            for g in range(n_cl):
                idx = clusters == g
                sg = Z[idx].T @ u[idx]
                meat += np.outer(sg, sg)
            V = (n_cl / (n_cl - 1.0)) * ((n - 1.0) / (n - k_p)) * ztz_inv @ meat @ ztz_inv
        assert np.allclose(m.se, np.sqrt(np.diag(V)), atol=1e-13)
        assert np.array_equal(m.std_errors, m.se)

    # 2. effect_inference() & ate_inference() live parity vs econml.dml.LinearDML
    em = LinearDML(model_y=Ridge(alpha=1.0), model_t=Ridge(alpha=1.0), cv=5, random_state=42)
    em.fit(Y, D, X=X)
    so_hc3 = so.causal.fit_linear_dml(
        Y, D, X, ml_y=Ridge(alpha=1.0), ml_t=Ridge(alpha=1.0), vcov="hc3", n_folds=5, seed=42
    )
    inf_so = so_hc3.effect_inference(X_te, alpha=0.05)
    inf_em = em.effect_inference(X_te)
    assert np.allclose(inf_so["estimates"], inf_em.point_estimate, atol=0.08)
    assert np.allclose(inf_so["std_errors"], inf_em.stderr, atol=0.025)
    assert np.all(inf_so["ci_lower"] < inf_so["estimates"])
    assert np.all(inf_so["estimates"] < inf_so["ci_upper"])

    ate_so = so_hc3.ate_inference(alpha=0.05)
    ate_em = em.ate_inference(X)
    assert abs(ate_so["ate"] - float(ate_em.mean_point)) < 0.05
    assert ate_so["conf_int"]["lower"] < 1.5 < ate_so["conf_int"]["upper"]
    assert so_hc3.n_obs == n
    assert so_hc3.to_dict()["fit_intercept"] is True

    # 3. fit_intercept=False vs econml.dml.LinearDML(fit_cate_intercept=False)
    Y_0 = (0.9 * X[:, 0] - 0.6 * X[:, 1] + 0.3 * X[:, 2]) * D + X[:, 0] + rng.normal(0.0, 0.5, n)
    em_0 = LinearDML(
        model_y=Ridge(alpha=1.0),
        model_t=Ridge(alpha=1.0),
        fit_cate_intercept=False,
        cv=5,
        random_state=42,
    ).fit(Y_0, D, X=X)
    so_0 = so.causal.fit_linear_dml(
        Y_0,
        D,
        X,
        ml_y=Ridge(alpha=1.0),
        ml_t=Ridge(alpha=1.0),
        fit_intercept=False,
        vcov="hc1",
        n_folds=5,
        seed=42,
    )
    assert so_0.intercept == 0.0
    assert len(so_0.se) == 3
    assert np.allclose(so_0.coef, em_0.coef_, atol=0.04)


def test_dr_learner_forest_custom_final_model_and_controls_vs_econml() -> None:
    """`fit_dr_learner` with `final_model='forest'`, `'linear'`, custom sklearn, and `w` controls."""
    rng = np.random.default_rng(1414)
    n = 1400
    X_all = rng.uniform(-1.0, 1.0, size=(n, 5))
    X_het, W_ctrl = X_all[:, :2], X_all[:, 2:]
    ps = 1.0 / (1.0 + np.exp(-(0.5 * X_het[:, 0] - 0.5 * W_ctrl[:, 0])))
    D = (rng.uniform(size=n) < ps).astype(float)
    tau_nl = 1.5 + 1.2 * np.sin(np.pi * X_het[:, 0]) + 0.8 * X_het[:, 1]
    Y = tau_nl * D + 0.9 * W_ctrl[:, 0] - 0.6 * W_ctrl[:, 1] + rng.normal(0.0, 0.5, n)

    X_te = rng.uniform(-0.85, 0.85, size=(100, 2))
    tau_te = 1.5 + 1.2 * np.sin(np.pi * X_te[:, 0]) + 0.8 * X_te[:, 1]

    # 1. final_model="forest" + BLB effect_inference()
    dr_for = so.causal.fit_dr_learner(
        Y,
        D,
        X_het,
        w=W_ctrl,
        ml_y=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
        final_model="forest",
        n_trees=120,
        n_folds=5,
        seed=42,
    )
    inf_for = dr_for.effect_inference(X_te, alpha=0.05)
    assert np.corrcoef(inf_for["estimates"], tau_te)[0, 1] > 0.90
    assert np.all(inf_for["std_errors"] > 0.0)
    cov_for = float(np.mean((inf_for["ci_lower"] <= tau_te) & (tau_te <= inf_for["ci_upper"])))
    assert cov_for >= 0.70

    # 2. final_model="linear" exact HC3 sandwich inference on dr_scores + parity vs EconML with W
    dr_lin = so.causal.fit_dr_learner(
        Y,
        D,
        X_het,
        w=W_ctrl,
        ml_y=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
        final_model="linear",
        vcov="hc3",
        n_folds=5,
        seed=42,
    )
    em_dr = DRLearner(
        model_propensity=LogisticRegression(C=1.0),
        model_regression=Ridge(alpha=1.0),
        model_final=StatsModelsLinearRegression(),
        cv=5,
        random_state=42,
    ).fit(Y, D, X=X_het, W=W_ctrl)
    assert abs(dr_lin.ate - float(em_dr.ate(X_het))) < 0.06
    assert np.corrcoef(dr_lin.effect(X_te), em_dr.effect(X_te))[0, 1] > 0.985

    inf_lin = dr_lin.effect_inference(X_te[:20], alpha=0.05)
    Z = np.column_stack([np.ones(n), X_het])
    g = dr_lin.dr_scores
    b_ols = np.linalg.lstsq(Z, g, rcond=None)[0]
    u_ols = g - Z @ b_ols
    ztz_inv = np.linalg.inv(Z.T @ Z)
    h_ols = np.sum((Z @ ztz_inv) * Z, axis=1)
    V_hc3 = ztz_inv @ (Z.T @ ((u_ols / (1.0 - h_ols))[:, None] ** 2 * Z)) @ ztz_inv
    Z_te = np.column_stack([np.ones(20), X_te[:20]])
    assert np.allclose(inf_lin["estimates"], Z_te @ b_ols, atol=1e-13)
    assert np.allclose(
        inf_lin["std_errors"], np.sqrt(np.einsum("ij,jk,ik->i", Z_te, V_hc3, Z_te)), atol=1e-13
    )

    # 3. Custom sklearn final_model + to_dict()
    dr_sk = so.causal.fit_dr_learner(
        Y,
        D,
        X_het,
        w=W_ctrl,
        ml_y=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0),
        final_model=RandomForestRegressor(n_estimators=60, max_depth=5, random_state=42, n_jobs=2),
        n_folds=5,
        seed=42,
    )
    assert np.corrcoef(dr_sk.effect(X_te), tau_te)[0, 1] > 0.88
    assert dr_sk.ate_se > 0.0
    d_dr = dr_sk.to_dict()
    assert abs(d_dr["ate"] - dr_sk.ate) < 1e-14
    assert len(d_dr["propensity_scores"]) == n


def test_policy_tree_depth3_max_thresholds_and_exact_global_optimality() -> None:
    """`fit_policy_tree` depth=3, `max_thresholds`, `predict`, 2D rewards, & exact global opt."""
    rng = np.random.default_rng(1515)

    # 1. Exact brute-force global optimality over ALL depth-2 and depth-3 axis-aligned partitions
    n_small = 24
    Xs = rng.uniform(-1.0, 1.0, size=(n_small, 2))
    gs = np.where((Xs[:, 0] * Xs[:, 1]) > 0.0, 1.5, -1.5) + rng.normal(0.0, 0.5, n_small)

    def _brute_optimal_sum(idx: np.ndarray, depth: int, min_leaf: int) -> float:
        best = max(0.0, float(gs[idx].sum()))
        if depth == 0 or len(idx) < 2 * min_leaf:
            return best
        for j in range(Xs.shape[1]):
            vals = np.unique(Xs[idx, j])
            for k in range(len(vals) - 1):
                thr = 0.5 * (vals[k] + vals[k + 1])
                left = idx[Xs[idx, j] <= thr]
                right = idx[Xs[idx, j] > thr]
                if len(left) < min_leaf or len(right) < min_leaf:
                    continue
                val = _brute_optimal_sum(left, depth - 1, min_leaf) + _brute_optimal_sum(
                    right, depth - 1, min_leaf
                )
                best = max(best, val)
        return best

    for d_lvl in (2, 3):
        pt = so.causal.fit_policy_tree(Xs, gs, depth=d_lvl, min_leaf_size=3)
        bf_val = _brute_optimal_sum(np.arange(n_small), d_lvl, 3) / n_small
        assert abs(pt.in_sample_value - bf_val) < 1e-12
        actions = pt.predict(Xs)
        ev = pt.evaluate(Xs, gs)
        assert abs(float(np.mean(actions * gs)) - ev["policy_value"]) < 1e-13
        assert abs(float(np.mean(actions)) - ev["treat_fraction"]) < 1e-13

    # 2. Depth=3 strictly dominates depth=1 & depth=2 on 3D parity (3-way XOR) + max_thresholds
    n_3d = 160
    X3 = rng.uniform(-1.0, 1.0, size=(n_3d, 3))
    g3 = np.where((X3[:, 0] * X3[:, 1] * X3[:, 2]) > 0.0, 2.0, -2.0)

    pt1 = so.causal.fit_policy_tree(X3, g3, depth=1, min_leaf_size=8, max_thresholds=15)
    pt2 = so.causal.fit_policy_tree(X3, g3, depth=2, min_leaf_size=8, max_thresholds=15)
    pt3 = so.causal.fit_policy_tree(X3, g3, depth=3, min_leaf_size=8, max_thresholds=15)
    assert pt3.depth <= 3 and pt3.max_depth == 3 and pt3.min_leaf_size == 8
    assert pt3.in_sample_value > pt2.in_sample_value + 0.35
    assert pt3.in_sample_value > pt1.in_sample_value + 0.50
    assert pt3.in_sample_value > 0.70

    # 3. 2D binary reward matrix [r0, r1] matches 1D DR-scores (r1 - r0) identically + to_dict()
    r0 = rng.normal(0.0, 0.4, n_3d)
    r1 = r0 + g3
    pt3_2d = so.causal.fit_policy_tree(
        X3, np.column_stack([r0, r1]), depth=3, min_leaf_size=8, max_thresholds=15
    )
    assert np.array_equal(pt3.predict(X3), pt3_2d.predict(X3))
    assert abs(pt3.in_sample_value - pt3_2d.in_sample_value) < 1e-13
    d_pt = pt3.to_dict()
    assert d_pt["max_depth"] == 3
    assert d_pt["tree"]["type"] == "split"
