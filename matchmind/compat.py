"""Make ``import sklearn`` work even when scikit-learn cannot be installed.

The three MatchMind factors do ``from sklearn.linear_model import ...`` at import
time. On a machine with no internet (so ``pip install scikit-learn`` fails) that
import would blow up. Calling :func:`ensure_sklearn` first registers a small
numpy/scipy-backed fallback (see ``_sklearn_fallback/``) *only* when the genuine
package is absent -- a real install always wins.

Usage (already done by ``matchmind.pipeline`` and the data loaders)::

    from matchmind.compat import ensure_sklearn
    ensure_sklearn()
    import factor_couch_coach  # its `import sklearn` now resolves
"""

from __future__ import annotations

import importlib
import os
import sys

_FALLBACK_DIR = os.path.join(os.path.dirname(__file__), "_sklearn_fallback")
_installed = False


def _is_fallback(mod) -> bool:
    return getattr(mod, "__version__", "").endswith("matchmind-fallback")


def ensure_sklearn() -> str:
    """Guarantee ``import sklearn`` succeeds. Returns 'real' or 'fallback'."""
    global _installed
    if not _installed:
        try:
            mod = importlib.import_module("sklearn")
            importlib.import_module("sklearn.linear_model")
            if not _is_fallback(mod):
                return "real"
        except Exception:
            pass
        if _FALLBACK_DIR not in sys.path:
            sys.path.append(_FALLBACK_DIR)
        _installed = True

    mod = importlib.import_module("sklearn")
    importlib.import_module("sklearn.linear_model")
    return "fallback" if _is_fallback(mod) else "real"


def sklearn_kind() -> str:
    """Report which sklearn is active without side effects beyond ensure()."""
    return ensure_sklearn()
