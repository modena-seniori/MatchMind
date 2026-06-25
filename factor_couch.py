"""Compatibility wrapper for the split factor modules.

The original `factor_couch.py` bundled two unrelated factor families:
- coach alpha
- spatial dominance / xG

Those implementations now live in:
- `factor_couch_coach.py`
- `factor_couch_spatial.py`
"""

from factor_couch_coach import calculate_static_coach_factor
from factor_couch_spatial import (
    build_player_spatial_features,
    build_team_spatial_dominance,
    generate_danger_weights,
    calculate_match_expected_goals,
    fit_xg_model,
)

