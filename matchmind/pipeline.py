"""Run every factor and assemble one per-match feature table.

The classification / scoring model wants a single row per match with all factor
outputs joined on ``match_id``. This module calls each factor (unmodified) via
the adapters in :mod:`matchmind.loaders` and returns that table.

Columns produced (all keyed by ``match_id``):

  Proj_Home_xG, Proj_Away_xG          -- from factor_couch_spatial (xG model)
  home_coach_alpha, away_coach_alpha  -- from factor_couch_coach
  home_matchup_adv                    -- from factor_one (A = home perspective)
  home_score, away_score              -- carried through as regression targets

Factors that lack data for a given match contribute a neutral 0.0, never a
fabricated value.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .compat import ensure_sklearn

ensure_sklearn()  # guarantee the factors' `import sklearn` resolves

import factor_couch_coach as coach_factor  # noqa: E402
import factor_couch_spatial as spatial_factor  # noqa: E402
import factor_one as matchup_factor  # noqa: E402

from . import loaders  # noqa: E402


def run_coach(matches: pd.DataFrame,
              manager_map: Optional[pd.DataFrame] = None,
              squad_value_map: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Return ``[manager_id, Coach_Alpha]`` from the coach factor."""
    coach_in = loaders.build_coach_input(matches, manager_map, squad_value_map)
    return coach_factor.calculate_static_coach_factor(coach_in)


def run_spatial(matches: pd.DataFrame,
                shots: Optional[pd.DataFrame] = None,
                events: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Return ``[match_id, Proj_Home_xG, Proj_Away_xG]`` from the spatial factor.

    Pass ``events`` (a full feed with ``[match_id, team_id, action_type,
    x_coord, y_coord]``) when available; otherwise ``shots`` is adapted into a
    shots-only offensive feed via ``loaders.build_spatial_events``.
    """
    if events is None:
        if shots is None:
            raise ValueError("run_spatial needs either events or shots.")
        events = loaders.build_spatial_events(shots)
    team_spatial = spatial_factor.build_team_spatial_dominance(events)
    # The factor keys team features by (match_id, team_id); collapse to a
    # season-level per-team profile so a team without shots in a given match
    # still has a spatial signature.
    team_cols = [c for c in team_spatial.columns if c.startswith(("Off_", "Def_"))]
    team_profile = team_spatial.groupby("team_id")[team_cols].mean().reset_index()
    # calculate_match_expected_goals needs a full 200-zone Off_ AND Def_ vector.
    # A shots-only event feed contains no defensive actions, so those columns are
    # absent; add the missing zone columns as 0.0 (structural completion, not
    # invented signal) so the factor's vector math is well-defined. Build them in
    # one concat to avoid DataFrame fragmentation.
    x_bins, y_bins = 20, 10
    wanted = [f"{phase}_zone_{z}" for phase in ("Off", "Def") for z in range(x_bins * y_bins)]
    missing = [c for c in wanted if c not in team_profile.columns]
    if missing:
        zeros = pd.DataFrame(0.0, index=team_profile.index, columns=missing)
        team_profile = pd.concat([team_profile, zeros], axis=1)

    danger = spatial_factor.generate_danger_weights()
    schedule = loaders.build_schedule_with_xg(matches)
    threat = spatial_factor.calculate_match_expected_goals(schedule, team_profile, danger)
    return spatial_factor.fit_xg_model(threat)


def run_matchup(matches: pd.DataFrame, team_bundles: Dict[str, Dict]) -> pd.DataFrame:
    """Return ``[match_id, home_matchup_adv]`` from the matchup factor.

    ``team_bundles`` maps team name -> {"heatmaps": {...}, "ratings": {...}} from
    ``loaders.build_team_heatmaps_and_ratings``. For each match we compute the
    factor from the home team's perspective (positive => home advantage).
    """
    rows = []
    for _, m in matches.iterrows():
        home, away = str(m["home_team"]), str(m["away_team"])
        hb, ab = team_bundles.get(home), team_bundles.get(away)
        adv = 0.0
        if hb and ab and hb["heatmaps"] and ab["heatmaps"]:
            res = matchup_factor.matchup_advantage_factor(
                hb["heatmaps"], hb["ratings"], ab["heatmaps"], ab["ratings"]
            )
            adv = res["final_factor_score"]
        rows.append({"match_id": m["match_id"], "home_matchup_adv": adv})
    return pd.DataFrame(rows)


def assemble_features(
    matches: pd.DataFrame,
    shots: Optional[pd.DataFrame] = None,
    events: Optional[pd.DataFrame] = None,
    team_bundles: Optional[Dict[str, Dict]] = None,
    manager_map: Optional[pd.DataFrame] = None,
    squad_value_map: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Join all factor outputs into one per-match feature table.

    Provide ``events`` (full action feed) when available; else ``shots`` is used
    as a shots-only offensive proxy for the spatial factor.
    """
    feat = matches[["match_id", "home_team", "away_team"]].copy()
    if "home_score" in matches:
        feat["home_score"] = matches["home_score"].astype(float)
        feat["away_score"] = matches["away_score"].astype(float)

    # --- spatial xG ---
    has_spatial = (events is not None and not events.empty) or (shots is not None and not shots.empty)
    if has_spatial:
        try:
            xg = run_spatial(matches, shots=shots, events=events)
            feat = feat.merge(xg, on="match_id", how="left")
        except Exception as e:
            print(f"[pipeline] spatial factor skipped: {type(e).__name__}: {e}")
    for c in ("Proj_Home_xG", "Proj_Away_xG"):
        if c not in feat:
            feat[c] = 0.0
        feat[c] = feat[c].fillna(0.0)

    # --- coach alpha (per team, joined onto home/away) ---
    try:
        coach = run_coach(matches, manager_map, squad_value_map)  # [manager_id, Coach_Alpha]
        # manager_id defaults to team name in the loader, so join on team.
        alpha = dict(zip(coach["manager_id"].astype(str), coach["Coach_Alpha"]))
        feat["home_coach_alpha"] = feat["home_team"].astype(str).map(alpha).fillna(0.0)
        feat["away_coach_alpha"] = feat["away_team"].astype(str).map(alpha).fillna(0.0)
    except Exception as e:
        print(f"[pipeline] coach factor skipped: {type(e).__name__}: {e}")
        feat["home_coach_alpha"] = 0.0
        feat["away_coach_alpha"] = 0.0

    # --- matchup advantage ---
    if team_bundles:
        try:
            mu = run_matchup(matches, team_bundles)
            feat = feat.merge(mu, on="match_id", how="left")
        except Exception as e:
            print(f"[pipeline] matchup factor skipped: {type(e).__name__}: {e}")
    if "home_matchup_adv" not in feat:
        feat["home_matchup_adv"] = 0.0
    feat["home_matchup_adv"] = feat["home_matchup_adv"].fillna(0.0)

    return feat
