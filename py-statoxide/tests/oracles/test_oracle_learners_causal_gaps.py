"""Independent external-ecosystem oracle tests closing `so.learners` & `so.causal` model coverage.

Every test cross-checks StatOxide's fitted learner and causal model classes against mature
external scientific-Python ecosystems (`scikit-learn`, `scipy`, `statsmodels`, `econml`) plus
adversarial Tier-A/Tier-B numerical vectors (`RowMajor` C-order vs `ColMajor` F-order, `+1e7`
shifts, `1e-8`/`1e8` scales, collinearity, `p > n`, zero-weight rows, single-cluster, `NaN`).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import optimize as sp_opt
from scipy import special as sp_special
from scipy import stats as sp_stats
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import statoxide as so

pytestmark = pytest.mark.oracle


# ============================================================================
# 1. RidgeLearnerModel vs sklearn.linear_model.Ridge & SciPy SVD Hat Matrix
# ============================================================================


def test_ridge_learner_model_vs_sklearn_and_scipy() -> None:
    """Verify `RidgeLearnerModel` across fixed/CV, weights, layouts, shifts, scales, p>n."""
    rng = np.random.default_rng(202611)
    n, p = 140, 8
    x = rng.normal(size=(n, p))
    beta_true = np.array([1.5, -1.2, 0.8, 0.0, -0.5, 0.4, 0.0, 0.9])
    y = 2.3 + x @ beta_true + rng.normal(scale=0.6, size=n)
    lam = 3.5

    # Fixed lambda, C-order vs F-order vs sklearn.linear_model.Ridge
    m_c = so.learners.fit_ridge_learner(np.ascontiguousarray(x), y, lam=lam, fit_intercept=True)
    m_f = so.learners.fit_ridge_learner(np.asfortranarray(x), y, lam=lam, fit_intercept=True)
    assert isinstance(m_c, so.learners.RidgeLearnerModel)
    assert isinstance(m_f, so.learners.RidgeLearnerModel)

    sk = Ridge(alpha=lam, fit_intercept=True, solver="svd").fit(x, y)
    np.testing.assert_allclose(m_c.coef, sk.coef_, rtol=1e-11, atol=1e-11)
    assert math.isclose(m_c.intercept, float(sk.intercept_), rel_tol=1e-11, abs_tol=1e-11)
    np.testing.assert_allclose(m_c.coef, m_f.coef, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_c.predict(x), sk.predict(x), rtol=1e-11, atol=1e-11)
    assert math.isclose(m_c.lam, lam, rel_tol=1e-15)
    assert isinstance(m_c.to_dict(), dict)

    # Independent SciPy SVD hat matrix check for effective_df, gcv, loocv
    x_c = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x_c, full_matrices=False)
    shrink = (s**2) / (s**2 + lam)
    h_diag = (1.0 / n) + np.sum((u**2) * shrink[None, :], axis=1)
    exp_df = 1.0 + float(np.sum(shrink))
    resid = y - sk.predict(x)
    exp_gcv = float(np.mean(resid**2)) / ((1.0 - exp_df / n) ** 2)
    exp_loocv = float(np.mean((resid / (1.0 - h_diag)) ** 2))
    assert math.isclose(m_c.effective_df, exp_df, rel_tol=1e-11)
    assert math.isclose(m_c.gcv, exp_gcv, rel_tol=1e-11)
    assert math.isclose(m_c.loocv, exp_loocv, rel_tol=1e-11)

    # Weighted Ridge (including zero weights) vs sklearn with normalized weights sum(w) == n
    w = np.where(np.arange(n) % 13 == 0, 0.0, 0.5 + (np.arange(n) % 5) * 0.4)
    w_norm = w * (n / np.sum(w))
    m_w = so.learners.fit_ridge_learner(x, y, lam=lam, fit_intercept=True, weights=w)
    sk_w = Ridge(alpha=lam, fit_intercept=True, solver="svd").fit(x, y, sample_weight=w_norm)
    np.testing.assert_allclose(m_w.coef, sk_w.coef_, rtol=1e-10, atol=1e-10)
    assert math.isclose(m_w.intercept, float(sk_w.intercept_), rel_tol=1e-10, abs_tol=1e-10)

    # No-intercept + GCV / LOOCV grid selection
    m_ni = so.learners.fit_ridge_learner(x, y, lam=lam, fit_intercept=False)
    sk_ni = Ridge(alpha=lam, fit_intercept=False, solver="svd").fit(x, y)
    np.testing.assert_allclose(m_ni.coef, sk_ni.coef_, rtol=1e-11, atol=1e-11)
    assert m_ni.intercept == 0.0

    grid = np.array([0.01, 0.5, 5.0, 50.0])
    m_cv = so.learners.fit_ridge_learner(x, y, lambdas=grid, criterion="loocv")
    assert m_cv.lam in set(grid.tolist())

    # Adversarial: +1e7 shift invariance, 1e-8/1e8 scales, collinearity, p > n, NaN
    m_shift = so.learners.fit_ridge_learner(x + 1e7, y + 5e6, lam=lam, fit_intercept=True)
    np.testing.assert_allclose(m_shift.coef, sk.coef_, rtol=1e-7, atol=1e-7)

    for sc in (1e-8, 1e8):
        m_sc = so.learners.fit_ridge_learner(x * sc, y * sc, lam=lam * sc * sc, fit_intercept=True)
        np.testing.assert_allclose(m_sc.coef, sk.coef_, rtol=1e-10, atol=1e-10)
        assert math.isclose(m_sc.intercept / sc, float(sk.intercept_), rel_tol=1e-10, abs_tol=1e-10)

    x_coll = np.column_stack([x, x[:, 0] + 2.0 * x[:, 1]])
    m_coll = so.learners.fit_ridge_learner(x_coll, y, lam=lam)
    sk_coll = Ridge(alpha=lam, fit_intercept=True, solver="svd").fit(x_coll, y)
    np.testing.assert_allclose(m_coll.coef, sk_coll.coef_, rtol=1e-10, atol=1e-10)

    x_wide = rng.normal(size=(20, 45))
    y_wide = rng.normal(size=20)
    m_wide = so.learners.fit_ridge_learner(x_wide, y_wide, lam=2.0)
    sk_wide = Ridge(alpha=2.0, fit_intercept=True, solver="svd").fit(x_wide, y_wide)
    np.testing.assert_allclose(m_wide.coef, sk_wide.coef_, rtol=1e-10, atol=1e-10)

    x_nan = x.copy()
    x_nan[2, 3] = np.nan
    with pytest.raises(so.StatOxideError):
        so.learners.fit_ridge_learner(x_nan, y, lam=lam)


# ============================================================================
# 2. ElasticNetLearnerModel vs sklearn.linear_model.ElasticNet & Exact KKT
# ============================================================================


def test_elastic_net_learner_model_vs_sklearn_and_kkt() -> None:
    """Verify `ElasticNetLearnerModel` vs sklearn ElasticNet and exact KKT optimality."""
    rng = np.random.default_rng(202612)
    n, p = 160, 12
    x = rng.normal(size=(n, p))
    beta_true = np.zeros(p)
    beta_true[:4] = [2.0, -1.5, 1.1, -0.8]
    y = 1.4 + x @ beta_true + rng.normal(scale=0.5, size=n)

    lam, alpha = 0.08, 0.6
    m_c = so.learners.fit_elastic_net_learner(
        np.ascontiguousarray(x), y, alpha=alpha, lam=lam, tol=1e-12
    )
    m_f = so.learners.fit_elastic_net_learner(
        np.asfortranarray(x), y, alpha=alpha, lam=lam, tol=1e-12
    )
    assert isinstance(m_c, so.learners.ElasticNetLearnerModel)
    assert m_c.converged is True
    assert m_c.max_kkt_violation <= 1e-10
    assert math.isclose(m_c.lam, lam, rel_tol=1e-12)
    assert math.isclose(m_c.alpha, alpha, rel_tol=1e-12)
    assert m_c.iterations > 0
    assert isinstance(m_c.to_dict(), dict)

    sk = ElasticNet(alpha=lam, l1_ratio=alpha, fit_intercept=True, tol=1e-12, max_iter=20000).fit(
        x, y
    )
    np.testing.assert_allclose(m_c.coef, sk.coef_, rtol=1e-8, atol=1e-8)
    assert math.isclose(m_c.intercept, float(sk.intercept_), rel_tol=1e-8, abs_tol=1e-8)
    np.testing.assert_allclose(m_c.coef, m_f.coef, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_c.predict(x), sk.predict(x), rtol=1e-8, atol=1e-8)

    # Independent KKT optimality check (weighted, with zero-weight rows)
    w = np.where(np.arange(n) % 11 == 0, 0.0, 0.5 + (np.arange(n) % 4) * 0.5)
    m_w = so.learners.fit_elastic_net_learner(x, y, alpha=0.5, lam=0.1, tol=1e-11, weights=w)
    sk_w = ElasticNet(alpha=0.1, l1_ratio=0.5, fit_intercept=True, tol=1e-12, max_iter=20000).fit(
        x, y, sample_weight=w
    )
    np.testing.assert_allclose(m_w.coef, sk_w.coef_, rtol=1e-7, atol=1e-7)
    w_norm = w / np.sum(w)
    resid_w = y - m_w.predict(x)
    grad = -(x.T @ (w_norm * resid_w)) + 0.1 * 0.5 * m_w.coef
    for j in range(p):
        bj = float(m_w.coef[j])
        if bj > 0.0:
            assert abs(grad[j] + 0.1 * 0.5) < 1e-8
        elif bj < 0.0:
            assert abs(grad[j] - 0.1 * 0.5) < 1e-8
        else:
            assert abs(grad[j]) <= 0.1 * 0.5 + 1e-8

    # Adversarial: non-dyadic constant column + +1e7 y-shift + NaN rejection
    x_adv = x.copy()
    x_adv[:, -1] = 1.0 / 3.0
    m_base = so.learners.fit_elastic_net_learner(x_adv, y, alpha=0.5, lam=0.1, tol=1e-11)
    m_ysh = so.learners.fit_elastic_net_learner(x_adv, y + 1e7, alpha=0.5, lam=0.1, tol=1e-11)
    assert m_base.coef[-1] == 0.0
    np.testing.assert_allclose(m_ysh.coef, m_base.coef, rtol=1e-6, atol=1e-6)
    assert math.isclose(m_ysh.intercept - 1e7, m_base.intercept, rel_tol=1e-6, abs_tol=1e-6)

    y_nan = y.copy()
    y_nan[1] = np.nan
    with pytest.raises(so.StatOxideError):
        so.learners.fit_elastic_net_learner(x, y_nan, alpha=0.5, lam=0.1)


# ============================================================================
# 3. PenalizedLogitLearnerModel vs SciPy BFGS & sklearn LogisticRegression
# ============================================================================


def test_penalized_logit_learner_model_vs_scipy_minimize_and_sklearn() -> None:
    """Verify `PenalizedLogitLearnerModel` vs `scipy.optimize.minimize` & sklearn L2 logit."""
    rng = np.random.default_rng(202613)
    n, p = 200, 6
    x = rng.normal(size=(n, p))
    logits = -0.3 + 1.1 * x[:, 0] - 0.9 * x[:, 1] + 0.6 * x[:, 2]
    y = (rng.uniform(size=n) < sp_special.expit(logits)).astype(np.float64)
    lam = 0.05

    m_c = so.learners.fit_penalized_logit_learner(
        np.ascontiguousarray(x), y, lam=lam, alpha=0.0, tol=1e-10
    )
    m_f = so.learners.fit_penalized_logit_learner(
        np.asfortranarray(x), y, lam=lam, alpha=0.0, tol=1e-10
    )
    assert isinstance(m_c, so.learners.PenalizedLogitLearnerModel)
    assert m_c.converged is True
    assert math.isclose(m_c.lam, lam)
    assert math.isclose(m_c.alpha, 0.0)
    assert m_c.iterations > 0
    assert isinstance(m_c.to_dict(), dict)

    # Independent SciPy BFGS minimizing exact penalized average negative log-likelihood
    def _neg_obj(theta: np.ndarray) -> float:
        b0, b = theta[0], theta[1:]
        eta = b0 + x @ b
        nll = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        return nll + 0.5 * lam * float(np.dot(b, b))

    def _neg_grad(theta: np.ndarray) -> np.ndarray:
        b0, b = theta[0], theta[1:]
        p_hat = sp_special.expit(b0 + x @ b)
        diff = (p_hat - y) / n
        return np.concatenate([[float(np.sum(diff))], x.T @ diff + lam * b])

    def _neg_hess(theta: np.ndarray) -> np.ndarray:
        b0, b = theta[0], theta[1:]
        p_hat = sp_special.expit(b0 + x @ b)
        w_h = (p_hat * (1.0 - p_hat)) / n
        x_aug = np.column_stack([np.ones(n), x])
        hess = (x_aug * w_h[:, None]).T @ x_aug
        hess[1:, 1:] += lam * np.eye(p)
        return hess

    sp_res = sp_opt.minimize(
        _neg_obj, np.zeros(p + 1), jac=_neg_grad, hess=_neg_hess, method="Newton-CG", tol=1e-12
    )
    assert sp_res.success
    assert math.isclose(m_c.intercept, float(sp_res.x[0]), rel_tol=1e-6, abs_tol=1e-6)
    np.testing.assert_allclose(m_c.coef, sp_res.x[1:], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m_c.coef, m_f.coef, rtol=1e-10, atol=1e-10)
    assert math.isclose(m_c.objective, float(sp_res.fun), rel_tol=1e-7)

    # Cross-check vs sklearn.linear_model.LogisticRegression(C = 1 / (n * lam))
    sk_lr = LogisticRegression(C=1.0 / (n * lam), tol=1e-11, max_iter=1000).fit(x, y.astype(int))
    np.testing.assert_allclose(m_c.coef, sk_lr.coef_[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m_c.predict_proba(x), sk_lr.predict_proba(x)[:, 1], atol=1e-5)
    assert np.array_equal(m_c.predict(x), (m_c.predict_proba(x) >= 0.5).astype(np.int64))

    # Weighted ElasticNet penalized logit KKT optimality via SciPy expit
    w = 0.5 + (np.arange(n) % 4) * 0.5
    m_en = so.learners.fit_penalized_logit_learner(
        x, y, lam=0.04, alpha=0.5, tol=1e-9, weights=w, max_iter=200
    )
    assert m_en.converged is True
    w_norm = w / np.sum(w)
    p_hat = sp_special.expit(m_en.intercept + x @ m_en.coef)
    grad_en = x.T @ (w_norm * (p_hat - y)) + 0.04 * 0.5 * m_en.coef
    for j in range(p):
        bj = float(m_en.coef[j])
        if bj > 0.0:
            assert abs(grad_en[j] + 0.02) < 1e-5
        elif bj < 0.0:
            assert abs(grad_en[j] - 0.02) < 1e-5
        else:
            assert abs(grad_en[j]) <= 0.02 + 1e-5

    # Adversarial NaN rejection
    x_bad = x.copy()
    x_bad[0, 0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.learners.fit_penalized_logit_learner(x_bad, y, lam=lam)


# ============================================================================
# 4. SplineGamRegressorModel & SplineGamClassifierModel vs sklearn Spline
# ============================================================================


def test_spline_gam_regressor_and_classifier_models_vs_sklearn_spline() -> None:
    """Verify `SplineGamRegressorModel` & `SplineGamClassifierModel` vs sklearn Spline pipeline."""
    rng = np.random.default_rng(202614)
    n = 280
    x = rng.uniform(-2.0, 2.0, size=(n, 2))
    signal = np.sin(1.4 * x[:, 0]) + 0.4 * (x[:, 1] ** 2) - 0.5
    y_reg = signal + rng.normal(scale=0.25, size=n)
    y_cls = (rng.uniform(size=n) < sp_special.expit(1.8 * signal)).astype(np.float64)

    x_test = rng.uniform(-1.8, 1.8, size=(100, 2))
    sig_test = np.sin(1.4 * x_test[:, 0]) + 0.4 * (x_test[:, 1] ** 2) - 0.5

    sk_gam_reg = make_pipeline(SplineTransformer(n_knots=6, degree=3), Ridge(alpha=1.0)).fit(
        x, y_reg
    )
    sk_gam_cls = make_pipeline(
        SplineTransformer(n_knots=6, degree=3), LogisticRegression(C=2.0, max_iter=1000)
    ).fit(x, y_cls.astype(int))

    for kind in ("bspline", "natural"):
        m_reg_c = so.learners.fit_spline_gam_regressor(
            np.ascontiguousarray(x), y_reg, basis_kind=kind, n_basis=6, degree=3
        )
        m_reg_f = so.learners.fit_spline_gam_regressor(
            np.asfortranarray(x), y_reg, basis_kind=kind, n_basis=6, degree=3
        )
        assert isinstance(m_reg_c, so.learners.SplineGamRegressorModel)
        assert m_reg_c.basis_kind == kind
        assert m_reg_c.n_features == 2
        assert m_reg_c.n_basis == 6
        assert isinstance(m_reg_c.to_dict(), dict)

        pred_c = m_reg_c.predict(x_test)
        pred_f = m_reg_f.predict(x_test)
        np.testing.assert_allclose(pred_c, pred_f, rtol=1e-10, atol=1e-10)
        assert r2_score(sig_test, pred_c) > 0.90
        assert r2_score(sk_gam_reg.predict(x_test), pred_c) > 0.93

        m_cls_c = so.learners.fit_spline_gam_classifier(
            np.ascontiguousarray(x), y_cls, basis_kind=kind, n_basis=6, degree=3
        )
        m_cls_f = so.learners.fit_spline_gam_classifier(
            np.asfortranarray(x), y_cls, basis_kind=kind, n_basis=6, degree=3
        )
        assert isinstance(m_cls_c, so.learners.SplineGamClassifierModel)
        assert m_cls_c.basis_kind == kind
        assert m_cls_c.n_features == 2
        assert isinstance(m_cls_c.to_dict(), dict)

        proba_c = m_cls_c.predict_proba(x_test)
        proba_f = m_cls_f.predict_proba(x_test)
        np.testing.assert_allclose(proba_c, proba_f, rtol=1e-9, atol=1e-9)
        assert np.array_equal(m_cls_c.predict(x_test), (proba_c >= 0.5).astype(np.int64))
        sk_p = sk_gam_cls.predict_proba(x_test)[:, 1]
        assert float(np.corrcoef(proba_c, sk_p)[0, 1]) > 0.94

    # Adversarial NaN rejection
    x_nan = x.copy()
    x_nan[5, 1] = np.nan
    with pytest.raises(so.StatOxideError):
        so.learners.fit_spline_gam_regressor(x_nan, y_reg)
    with pytest.raises(so.StatOxideError):
        so.learners.fit_spline_gam_classifier(x_nan, y_cls)


# ============================================================================
# 5. Tree / RF / HistGBDT / GRF Handle Classes vs sklearn & SciPy
# ============================================================================


def test_tree_rf_hist_gbdt_and_grf_model_classes_vs_sklearn_and_scipy() -> None:
    """Verify all 10 tree/forest/GBDT/GRF classes against sklearn & analytical ground truth."""
    rng = np.random.default_rng(202615)
    n = 260
    x = rng.normal(size=(n, 4))
    y_reg = 2.0 * (x[:, 0] > 0.0) - 1.5 * (x[:, 1] > 0.2) + rng.normal(scale=0.35, size=n)
    y_cls = (rng.uniform(size=n) < sp_special.expit(2.2 * x[:, 0] - 1.4 * x[:, 1])).astype(
        np.float64
    )
    x_te = rng.normal(size=(80, 4))

    # 1. Exact depth-1 CART parity vs sklearn DecisionTreeRegressor & DecisionTreeClassifier
    dt_r = so.learners.fit_decision_tree_regressor(x, y_reg, max_depth=1, min_samples_leaf=5)
    sk_dtr = DecisionTreeRegressor(max_depth=1, min_samples_leaf=5, random_state=42).fit(x, y_reg)
    assert isinstance(dt_r, so.learners.DecisionTreeRegressor)
    np.testing.assert_allclose(dt_r.predict(x_te), sk_dtr.predict(x_te), rtol=1e-11, atol=1e-11)

    dt_c = so.learners.fit_decision_tree_classifier(x, y_cls, max_depth=1, min_samples_leaf=5)
    sk_dtc = DecisionTreeClassifier(max_depth=1, min_samples_leaf=5, random_state=42).fit(
        x, y_cls.astype(int)
    )
    assert isinstance(dt_c, so.learners.DecisionTreeClassifier)
    np.testing.assert_allclose(
        dt_c.predict_proba(x_te), sk_dtc.predict_proba(x_te)[:, 1], rtol=1e-11, atol=1e-11
    )

    # 2. RandomForestRegressor & RandomForestClassifier vs sklearn RandomForest*
    rf_r = so.learners.fit_random_forest_regressor(
        x, y_reg, n_trees=60, honesty=False, sample_fraction=0.8, min_samples_leaf=5, seed=42
    )
    sk_rfr = RandomForestRegressor(n_estimators=60, min_samples_leaf=5, random_state=42).fit(
        x, y_reg
    )
    assert isinstance(rf_r, so.learners.RandomForestRegressor)
    assert r2_score(sk_rfr.predict(x_te), rf_r.predict(x_te)) > 0.85
    # Kernel-weight identity: forest_weights @ y_train == predict
    np.testing.assert_allclose(rf_r.forest_weights(x_te) @ y_reg, rf_r.predict(x_te), atol=1e-10)

    rf_c = so.learners.fit_random_forest_classifier(
        x, y_cls, n_trees=60, honesty=False, sample_fraction=0.8, min_samples_leaf=5, seed=42
    )
    sk_rfc = RandomForestClassifier(n_estimators=60, min_samples_leaf=5, random_state=42).fit(
        x, y_cls.astype(int)
    )
    assert isinstance(rf_c, so.learners.RandomForestClassifier)
    assert roc_auc_score(y_cls.astype(int), rf_c.predict_proba(x)) > 0.80
    assert (
        float(np.corrcoef(rf_c.predict_proba(x_te), sk_rfc.predict_proba(x_te)[:, 1])[0, 1]) > 0.90
    )

    # 3. HistGbdtRegressor & HistGbdtClassifier vs sklearn HistGradientBoosting*
    gb_r = so.learners.fit_hist_gbdt_regressor(
        x, y_reg, n_estimators=40, learning_rate=0.1, min_samples_leaf=10, seed=42
    )
    sk_gbr = HistGradientBoostingRegressor(
        max_iter=40, learning_rate=0.1, min_samples_leaf=10, random_state=42
    ).fit(x, y_reg)
    assert isinstance(gb_r, so.learners.HistGbdtRegressor)
    assert r2_score(sk_gbr.predict(x_te), gb_r.predict(x_te)) > 0.85

    gb_c = so.learners.fit_hist_gbdt_classifier(
        x, y_cls, n_estimators=40, learning_rate=0.1, min_samples_leaf=10, seed=42
    )
    sk_gbc = HistGradientBoostingClassifier(
        max_iter=40, learning_rate=0.1, min_samples_leaf=10, random_state=42
    ).fit(x, y_cls.astype(int))
    assert isinstance(gb_c, so.learners.HistGbdtClassifier)
    assert (
        float(np.corrcoef(gb_c.predict_proba(x_te), sk_gbc.predict_proba(x_te)[:, 1])[0, 1]) > 0.90
    )

    # 4. GRF Regression, Quantile, Causal, and IV Forests vs SciPy / analytical ground truth
    grf_reg = so.learners.fit_grf_regression_forest(
        np.ascontiguousarray(x), y_reg, n_trees=60, min_node_size=5, num_groups=20, seed=42
    )
    grf_reg_f = so.learners.fit_grf_regression_forest(
        np.asfortranarray(x), y_reg, n_trees=60, min_node_size=5, num_groups=20, seed=42
    )
    assert isinstance(grf_reg, so.learners.GrfRegressionForest)
    np.testing.assert_allclose(
        grf_reg.predict_point(x_te), grf_reg_f.predict_point(x_te), atol=1e-11
    )
    assert r2_score(sk_rfr.predict(x_te), grf_reg.predict_point(x_te)) > 0.75

    # Quantile forest recovers N(0, 1) conditional quantiles matching scipy.stats.norm.ppf
    y_q = rng.normal(loc=0.0, scale=1.0, size=n)
    grf_q = so.learners.fit_grf_quantile_forest(
        x, y_q, quantiles=[0.1, 0.5, 0.9], n_trees=80, min_node_size=10, num_groups=20, seed=42
    )
    assert isinstance(grf_q, so.learners.GrfQuantileForest)
    q_preds = grf_q.predict(x_te, quantiles=[0.1, 0.5, 0.9])
    assert q_preds.shape == (len(x_te), 3)
    assert np.all(q_preds[:, 0] <= q_preds[:, 1]) and np.all(q_preds[:, 1] <= q_preds[:, 2])
    assert abs(float(np.mean(q_preds[:, 1])) - float(sp_stats.norm.ppf(0.5))) < 0.25
    assert abs(float(np.mean(q_preds[:, 2])) - float(sp_stats.norm.ppf(0.9))) < 0.35

    # Causal forest recovers true ATE = 2.0 on randomized treatment
    w_treat = (rng.uniform(size=n) < 0.5).astype(np.float64)
    y_cf = (
        1.0
        + 0.5 * x[:, 0]
        + (2.0 + 0.8 * (x[:, 0] > 0.0)) * w_treat
        + rng.normal(scale=0.4, size=n)
    )
    grf_cf = so.learners.fit_grf_causal_forest(
        x, y_cf, w_treat, n_trees=60, min_node_size=5, num_groups=20, seed=42
    )
    assert isinstance(grf_cf, so.learners.GrfCausalForest)
    assert abs(grf_cf.global_ate - 2.4) < 0.45

    # IV forest recovers true LATE = 1.5 with randomized encouragement Z
    z_inst = (rng.uniform(size=n) < 0.5).astype(np.float64)
    u_conf = rng.normal(scale=0.5, size=n)
    w_endog = 0.8 * z_inst + 0.4 * u_conf + rng.normal(scale=0.2, size=n)
    y_iv = 1.0 + 1.5 * w_endog + 0.6 * u_conf + rng.normal(scale=0.3, size=n)
    grf_iv = so.learners.fit_grf_iv_forest(
        x, y_iv, w_endog, z_inst, n_trees=60, min_node_size=5, num_groups=20, seed=42
    )
    assert isinstance(grf_iv, so.learners.GrfIvForest)
    assert abs(grf_iv.global_late - 1.5) < 0.45


# ============================================================================
# 6. Causal Model Classes vs EconML, statsmodels, and Exact Policy Oracle
# ============================================================================


def test_causal_dml_dr_cate_and_policy_tree_classes_vs_econml_and_statsmodels() -> None:
    """Verify all 7 `so.causal` model classes vs EconML, statsmodels, and brute-force oracle."""
    econml_dml = pytest.importorskip("econml.dml")
    econml_dr = pytest.importorskip("econml.dr")
    econml_meta = pytest.importorskip("econml.metalearners")

    rng = np.random.default_rng(202616)
    n = 320
    x = rng.normal(size=(n, 3))
    w = rng.normal(size=(n, 2))
    tau_true = 1.5 + 0.9 * x[:, 0] - 0.6 * x[:, 1]
    t_cont = 0.5 * w[:, 0] - 0.4 * x[:, 0] + rng.normal(scale=1.0, size=n)
    y_cont = 0.8 * w[:, 0] - 0.5 * w[:, 1] + tau_true * t_cont + rng.normal(scale=0.5, size=n)

    p_bin = sp_special.expit(0.5 * x[:, 0] - 0.4 * w[:, 0])
    d_bin = (rng.uniform(size=n) < p_bin).astype(np.float64)
    y_bin = 0.6 * w[:, 0] + 0.4 * x[:, 1] + tau_true * d_bin + rng.normal(scale=0.5, size=n)
    x_new = rng.normal(size=(30, 3))
    tau_new = 1.5 + 0.9 * x_new[:, 0] - 0.6 * x_new[:, 1]

    # 1. LinearDml: exact 2nd-stage HC3 parity vs statsmodels.OLS + live EconML LinearDML
    ldml_c = so.causal.fit_linear_dml(
        y_cont,
        t_cont,
        np.ascontiguousarray(x),
        w=w,
        ml_y="ridge",
        ml_t="ridge",
        vcov="hc3",
        seed=42,
    )
    ldml_f = so.causal.fit_linear_dml(
        y_cont, t_cont, np.asfortranarray(x), w=w, ml_y="ridge", ml_t="ridge", vcov="hc3", seed=42
    )
    assert isinstance(ldml_c, so.causal.LinearDml)
    np.testing.assert_allclose(ldml_c.coef, ldml_f.coef, rtol=1e-11, atol=1e-11)
    assert isinstance(ldml_c.to_dict(), dict)

    # Exact statsmodels HC3 cross-check on residualized Robinson 2nd stage
    z_rob = np.column_stack([np.ones(n), x]) * ldml_c.t_tilde[:, None]
    sm_rob = sm.OLS(ldml_c.y_tilde, z_rob).fit(cov_type="HC3")
    assert math.isclose(ldml_c.intercept, float(sm_rob.params[0]), rel_tol=1e-10, abs_tol=1e-10)
    np.testing.assert_allclose(ldml_c.coef, sm_rob.params[1:], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ldml_c.std_errors, sm_rob.bse, rtol=1e-10, atol=1e-10)

    em_ldml = econml_dml.LinearDML(
        model_y=Ridge(alpha=1.0), model_t=Ridge(alpha=1.0), cv=5, random_state=42
    ).fit(y_cont, t_cont, X=x, W=w)
    assert abs(ldml_c.ate - float(em_ldml.ate(X=x))) < 0.15
    assert r2_score(em_ldml.effect(x_new), ldml_c.effect(x_new)) > 0.90
    assert ldml_c.ate_inference()["se"] > 0.0
    assert ldml_c.effect_inference(x_new)["estimates"].shape == (len(x_new),)

    # 2. SparseLinearDml vs live EconML SparseLinearDML
    sldml = so.causal.fit_sparse_linear_dml(
        y_cont, t_cont, x, w=w, ml_y="ridge", ml_t="ridge", seed=42
    )
    em_sldml = econml_dml.SparseLinearDML(
        model_y=Ridge(alpha=1.0), model_t=Ridge(alpha=1.0), cv=5, random_state=42
    ).fit(y_cont, t_cont, X=x, W=w)
    assert isinstance(sldml, so.causal.SparseLinearDml)
    assert abs(sldml.ate - float(em_sldml.ate(X=x))) < 0.25
    assert r2_score(tau_new, sldml.effect(x_new)) > 0.85

    # 3. NonParamDml vs live EconML NonParamDML
    npdml = so.causal.fit_nonparam_dml(
        y_cont, t_cont, x, w=w, ml_y="ridge", ml_t="ridge", ml_final="ridge", seed=42
    )
    em_npdml = econml_dml.NonParamDML(
        model_y=Ridge(alpha=1.0),
        model_t=Ridge(alpha=1.0),
        model_final=Ridge(alpha=1.0),
        cv=5,
        random_state=42,
    ).fit(y_cont, t_cont, X=x, W=w)
    assert isinstance(npdml, so.causal.NonParamDml)
    assert abs(npdml.ate - float(em_npdml.ate(X=x))) < 0.25
    assert r2_score(tau_new, npdml.effect(x_new)) > 0.80

    # 4. CausalForestDml vs live EconML CausalForestDML
    cfdml = so.causal.fit_causal_forest_dml(
        y_cont, t_cont, x, w=w, ml_y="ridge", ml_t="ridge", n_trees=60, num_groups=20, seed=42
    )
    em_cfdml = econml_dml.CausalForestDML(
        model_y=Ridge(alpha=1.0),
        model_t=Ridge(alpha=1.0),
        n_estimators=60,
        cv=5,
        random_state=42,
    ).fit(y_cont, t_cont, X=x, W=w)
    assert isinstance(cfdml, so.causal.CausalForestDml)
    assert abs(cfdml.ate - float(em_cfdml.ate(X=x))) < 0.35
    assert cfdml.effect_inference(x_new)["estimates"].shape == (len(x_new),)

    # 5. DrLearner vs statsmodels OLS on DR scores + live EconML DRLearner
    drl = so.causal.fit_dr_learner(
        y_bin, d_bin, x, w=w, ml_y="ridge", ml_m="logit", final_model="ols", vcov="hc3", seed=42
    )
    assert isinstance(drl, so.causal.DrLearner)
    sm_dr = sm.OLS(drl.dr_scores, np.column_stack([np.ones(n), x])).fit(cov_type="HC3")
    np.testing.assert_allclose(
        drl.effect(x_new), np.column_stack([np.ones(len(x_new)), x_new]) @ sm_dr.params, rtol=1e-9
    )
    em_dr = econml_dr.DRLearner(
        model_regression=Ridge(alpha=1.0),
        model_propensity=LogisticRegression(C=1.0),
        model_final=Ridge(alpha=1e-4),
        cv=5,
        random_state=42,
    ).fit(y_bin, d_bin, X=x, W=w)
    assert abs(drl.ate - float(em_dr.ate(X=x))) < 0.25

    # 6. CateModel (S/T/X/R learners) vs live EconML metalearners
    s_m = so.causal.fit_s_learner(y_bin, d_bin, x, ml_overall="rf", seed=42)
    t_m = so.causal.fit_t_learner(y_bin, d_bin, x, ml_0="ridge", ml_1="ridge", seed=42)
    x_m = so.causal.fit_x_learner(
        y_bin, d_bin, x, ml_0="ridge", ml_1="ridge", ml_m="logit", seed=42
    )
    r_m = so.causal.fit_r_learner(
        y_bin,
        d_bin,
        x,
        ml_y="ridge",
        ml_t="logit",
        ml_tau="ridge",
        discrete_treatment=True,
        seed=42,
    )
    for cm in (s_m, t_m, x_m, r_m):
        assert isinstance(cm, so.causal.CateModel)
        assert cm.effect(x_new).shape == (len(x_new),)
    em_t = econml_meta.TLearner(models=Ridge(alpha=1.0)).fit(y_bin, d_bin, X=x)
    assert abs(t_m.ate - float(em_t.ate(X=x))) < 0.20
    assert abs(x_m.ate - float(em_t.ate(X=x))) < 0.25
    assert abs(r_m.ate - float(em_t.ate(X=x))) < 0.25

    # 7. PolicyTree vs exact independent brute-force depth-1 optimal value oracle + SciPy CI
    x_pol = rng.normal(size=(80, 2))
    rewards = np.column_stack(
        [np.zeros(80), np.where(x_pol[:, 0] > 0.2, 2.0, -1.5) + rng.normal(scale=0.1, size=80)]
    )
    pt = so.causal.fit_policy_tree(x_pol, rewards, depth=1, min_leaf_size=5)
    assert isinstance(pt, so.causal.PolicyTree)

    # Independent brute-force optimal depth-1 split value
    best_val = max(float(np.mean(rewards[:, 0])), float(np.mean(rewards[:, 1])))
    for j in range(2):
        vals = np.unique(x_pol[:, j])
        for thr in vals:
            left = x_pol[:, j] <= thr
            right = ~left
            if np.sum(left) < 5 or np.sum(right) < 5:
                continue
            val = (
                max(float(np.sum(rewards[left, 0])), float(np.sum(rewards[left, 1])))
                + max(float(np.sum(rewards[right, 0])), float(np.sum(rewards[right, 1])))
            ) / 80.0
            best_val = max(best_val, val)
    assert math.isclose(pt.in_sample_value, best_val, rel_tol=1e-10, abs_tol=1e-10)
    ev = pt.evaluate(x_pol, rewards, alpha=0.05)
    chosen = rewards[np.arange(80), pt.predict(x_pol)]
    assert math.isclose(ev["policy_value"], float(np.mean(chosen)), rel_tol=1e-12)
    z95 = float(sp_stats.norm.ppf(0.975))
    exp_se = float(np.std(chosen, ddof=1) / math.sqrt(80))
    assert math.isclose(ev["se"], exp_se, rel_tol=1e-10)
    ci_ev = ev["conf_int"]
    assert math.isclose(ci_ev["upper"] - ci_ev["lower"], 2.0 * z95 * exp_se, rel_tol=1e-10)

    # Adversarial checks: NaN rejection and single-cluster LinearDml rejection
    y_bad = y_cont.copy()
    y_bad[0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.causal.fit_linear_dml(y_bad, t_cont, x, w=w)
    with pytest.raises(so.StatOxideError):
        so.causal.fit_linear_dml(
            y_cont, t_cont, x, w=w, vcov="cluster", clusters=np.zeros(n, dtype=np.int64)
        )
