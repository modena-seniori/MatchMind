"""Minimal, self-contained stand-in for scikit-learn.

This package is *only* placed on ``sys.path`` by ``matchmind.compat`` when the
real scikit-learn is not importable (e.g. an offline machine where
``pip install scikit-learn`` is impossible). It implements just the pieces the
MatchMind factors use -- ``sklearn.linear_model.LinearRegression`` and
``sklearn.linear_model.Ridge`` -- backed by numpy/scipy closed-form solutions.

It never shadows a genuine scikit-learn install: ``matchmind.compat`` imports
the real package first and only falls back to this one on ImportError.
"""

__all__ = ["linear_model"]
__version__ = "0.0-matchmind-fallback"
