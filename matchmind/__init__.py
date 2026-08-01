"""MatchMind: assemble football match factors into a score/result model.

Public surface:

- ``matchmind.compat.ensure_sklearn`` -- guarantee sklearn is importable.
- ``matchmind.loaders``  -- adapt downloaded Sofascore data into each factor's
  required input schema (without modifying the factors).
- ``matchmind.pipeline`` -- run every factor and assemble one feature table.
- ``matchmind.model``    -- xG-driven goal regression -> Poisson -> H/D/A and
  over/under probabilities.
"""

import warnings

# Quiet third-party noise we can't fix from here:
#  - pandas emitting a version-mismatch UserWarning for numexpr/bottleneck.
#  - a PerformanceWarning from the spatial factor's incremental column building.
warnings.filterwarnings("ignore", message=".*numexpr.*")
warnings.filterwarnings("ignore", message=".*bottleneck.*")
try:  # pandas may or may not expose PerformanceWarning depending on version
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except Exception:
    pass

from . import compat  # noqa: F401,E402

__all__ = ["compat", "loaders", "pipeline", "model", "evaluate"]
