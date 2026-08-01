import numpy as np

from matchmind.compat import ensure_sklearn


def test_ensure_sklearn_returns_kind():
    assert ensure_sklearn() in ("real", "fallback")


def test_ols_recovers_linear():
    ensure_sklearn()
    from sklearn.linear_model import LinearRegression
    X = np.array([[0], [1], [2], [3], [4]], float)
    y = 3.0 + 2.0 * X.ravel()
    m = LinearRegression().fit(X, y)
    assert abs(m.intercept_ - 3.0) < 1e-6
    assert abs(m.coef_[0] - 2.0) < 1e-6
    assert abs(m.predict([[10]])[0] - 23.0) < 1e-6


def test_ridge_shrinks_but_stays_reasonable():
    ensure_sklearn()
    from sklearn.linear_model import Ridge
    X = np.array([[0], [1], [2], [3], [4]], float)
    y = 3.0 + 2.0 * X.ravel()
    m = Ridge(alpha=1.0).fit(X, y)
    # Ridge shrinks the slope toward 0 relative to OLS's 2.0.
    assert 0.0 < m.coef_[0] < 2.0
    # Intercept never penalised, so it rises to compensate.
    assert m.intercept_ > 3.0


def test_ridge_alpha_zero_matches_ols():
    ensure_sklearn()
    from sklearn.linear_model import Ridge, LinearRegression
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.3
    a = Ridge(alpha=0.0).fit(X, y)
    b = LinearRegression().fit(X, y)
    assert np.allclose(a.coef_, b.coef_, atol=1e-6)
    assert abs(a.intercept_ - b.intercept_) < 1e-6
