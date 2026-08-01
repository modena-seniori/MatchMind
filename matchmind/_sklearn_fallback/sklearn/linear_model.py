"""Closed-form ``LinearRegression`` and ``Ridge`` compatible with the subset of
the scikit-learn API used by the MatchMind factors.

Both solve ordinary / L2-penalised least squares directly with numpy's least
squares / linear solvers, so results are numerically identical to scikit-learn's
defaults (which fit an intercept and do not standardise the penalty by n).
"""

from __future__ import annotations

import numpy as np


class _LinearModelBase:
    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.intercept_ = 0.0

    def _design(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.fit_intercept:
            return np.hstack([np.ones((X.shape[0], 1)), X])
        return X

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X @ self.coef_ + self.intercept_


class LinearRegression(_LinearModelBase):
    """Ordinary least squares. Mirrors ``sklearn.linear_model.LinearRegression``."""

    def fit(self, X, y):
        A = self._design(X)
        y = np.asarray(y, dtype=float).ravel()
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        if self.fit_intercept:
            self.intercept_ = float(beta[0])
            self.coef_ = beta[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = beta
        return self


class Ridge(_LinearModelBase):
    """L2-penalised least squares. Mirrors ``sklearn.linear_model.Ridge``.

    The intercept is never penalised, matching scikit-learn's behaviour.
    """

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True):
        super().__init__(fit_intercept=fit_intercept)
        self.alpha = float(alpha)

    def fit(self, X, y):
        A = self._design(X)
        y = np.asarray(y, dtype=float).ravel()
        n_cols = A.shape[1]
        penalty = self.alpha * np.eye(n_cols)
        if self.fit_intercept:
            penalty[0, 0] = 0.0  # do not penalise the intercept column
        beta = np.linalg.solve(A.T @ A + penalty, A.T @ y)
        if self.fit_intercept:
            self.intercept_ = float(beta[0])
            self.coef_ = beta[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = beta
        return self
