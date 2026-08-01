"""Adapt downloaded Sofascore data into each factor's required input schema.

The three factors are consumed **unmodified**; every adaptation lives here.

Required input schemas (from the factor sources):

- ``factor_couch_coach.calculate_static_coach_factor``:
    DataFrame with columns ``[manager_id, squad_value, points_earned]`` (one row
    per manager-match).

- ``factor_couch_spatial``:
    * ``build_team_spatial_dominance`` -> event rows with
      ``[match_id, team_id, action_type, x_coord, y_coord]``.
    * ``calculate_match_expected_goals`` -> a schedule with
      ``[match_id, home_team, away_team, home_xG_actual, away_xG_actual]``.

- ``factor_one.matchup_advantage_factor``:
    per-team ``heatmaps: {player -> [(x, y), ...]}`` and ``ratings: {player -> float}``.

Each loader reads the CSV/parquet cache produced by ``download_data.py`` so the
whole pipeline runs offline once the data has been fetched. The functions accept
already-loaded DataFrames too, which keeps them unit-testable without any files.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

Point = Tuple[float, float]

# Sofascore action_type buckets, aligned with factor_couch_spatial's vocabulary.
DEFENSIVE_ACTIONS = ["Tackle", "Interception", "Clearance", "Block", "Foul"]
OFFENSIVE_ACTIONS = ["Pass", "Dribble", "Shot", "Cross", "KeyPass"]


# ---------------------------------------------------------------------------
# small IO helpers
# ---------------------------------------------------------------------------
def _read(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python download_data.py` first (needs internet)."
        )
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Coach factor
# ---------------------------------------------------------------------------
def points_from_scores(home_score: int, away_score: int) -> Tuple[int, int]:
    """Football points: win=3, draw=1, loss=0. Returns (home_pts, away_pts)."""
    if home_score > away_score:
        return 3, 0
    if home_score < away_score:
        return 0, 3
    return 1, 1


def build_coach_input(
    matches: pd.DataFrame,
    manager_map: pd.DataFrame | None = None,
    squad_value_map: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble ``[manager_id, squad_value, points_earned]`` from match results.

    ``matches`` must have ``[match_id, home_team, away_team, home_score, away_score]``.
    Points are derived from the scoreline. ``manager_id`` and ``squad_value`` are
    NOT reliably in Sofascore match dicts, so they are joined from optional maps:

    - ``manager_map``:      ``[team, manager_id]`` (or ``[match_id, team, manager_id]``)
    - ``squad_value_map``:  ``[team, squad_value]`` (or per match_id)

    When a map is missing, that column is filled from the match dict if present,
    else with a neutral placeholder so the factor still runs. The factor itself
    zeroes out managers with < 20 matches, so placeholders never leak signal.
    """
    rows = []
    for _, m in matches.iterrows():
        hp, ap = points_from_scores(m["home_score"], m["away_score"])
        rows.append({"match_id": m["match_id"], "team": m["home_team"], "points_earned": hp})
        rows.append({"match_id": m["match_id"], "team": m["away_team"], "points_earned": ap})
    long = pd.DataFrame(rows)

    # manager_id
    if manager_map is not None:
        keys = [c for c in ["match_id", "team"] if c in manager_map.columns]
        long = long.merge(manager_map, on=keys, how="left")
    if "manager_id" not in long.columns:
        # Fall back to team identity as a stable per-club "manager" proxy.
        long["manager_id"] = long["team"].astype(str)
    long["manager_id"] = long["manager_id"].fillna(long["team"].astype(str))

    # squad_value
    if squad_value_map is not None:
        keys = [c for c in ["match_id", "team"] if c in squad_value_map.columns]
        long = long.merge(squad_value_map, on=keys, how="left")
    if "squad_value" not in long.columns:
        long["squad_value"] = np.nan
    # Neutral placeholder keeps the log-value regression well-defined; the factor
    # only uses it to build a baseline, and thin managers are zeroed anyway.
    long["squad_value"] = long["squad_value"].fillna(long["squad_value"].median())
    if long["squad_value"].isna().all():
        long["squad_value"] = 1.0

    return long[["manager_id", "squad_value", "points_earned"]]


# ---------------------------------------------------------------------------
# Spatial factor
# ---------------------------------------------------------------------------
def build_spatial_events(shots: pd.DataFrame) -> pd.DataFrame:
    """Best-available event feed for spatial dominance from Sofascore shot maps.

    ScraperFC does not expose a full Opta-style event stream; the richest x/y
    action data it *does* give per match is the shot map (``scrape_match_shots``)
    plus heatmaps. We map shots to the factor's ``action_type`` vocabulary:
    shots -> 'Shot' (offensive). Coordinates are passed through on Sofascore's
    0-100 x 0-100 grid, which matches the factor's default ``pitch_length/width``.

    ``shots`` must contain ``[match_id, team_id, x, y]`` (and optionally a shot
    outcome). Returns ``[match_id, team_id, action_type, x_coord, y_coord]``.

    NOTE: this is an approximation -- with only shots the "defense" phase is
    sparse. When a fuller event source is wired in, feed it here with the same
    output columns and the factor is unchanged.
    """
    df = shots.copy()
    df["action_type"] = "Shot"
    df = df.rename(columns={"x": "x_coord", "y": "y_coord"})
    cols = ["match_id", "team_id", "action_type", "x_coord", "y_coord"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"shots is missing columns {missing}; got {list(df.columns)}")
    return df[cols]


def build_schedule_with_xg(matches: pd.DataFrame) -> pd.DataFrame:
    """Schedule for ``calculate_match_expected_goals`` / ``fit_xg_model``.

    ``matches`` must have ``[match_id, home_team, away_team, home_xG_actual,
    away_xG_actual]``. If actual xG is absent, goals are used as a proxy target
    (documented, so the caller can decide). Returns the columns the factor needs.
    """
    df = matches.copy()
    if "home_xG_actual" not in df.columns and "home_score" in df.columns:
        df["home_xG_actual"] = df["home_score"].astype(float)
        df["away_xG_actual"] = df["away_score"].astype(float)
    need = ["match_id", "home_team", "away_team", "home_xG_actual", "away_xG_actual"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"schedule is missing columns {missing}")
    return df[need]


# ---------------------------------------------------------------------------
# Matchup factor
# ---------------------------------------------------------------------------
def heatmap_points(heat_df: pd.DataFrame, weighted: bool = True) -> List[Point]:
    """Turn a Sofascore heatmap (``[x, y, count]`` cells) into a point list.

    factor_one measures overlap between point clouds. Sofascore returns a grid
    of cells with a ``count``; we emit each cell as an ``(x, y)`` point. With
    ``weighted`` (default), a cell's ``count`` scales how much it contributes by
    repeating hot cells (capped) -- so busy zones dominate the overlap integral,
    matching the factor's intent that "where a player actually is" matters most.
    """
    if heat_df.empty:
        return []
    pts: List[Point] = []
    counts = heat_df["count"].to_numpy(dtype=float) if "count" in heat_df else np.ones(len(heat_df))
    scale = counts / counts.max() if counts.max() > 0 else counts
    for (x, y), s in zip(heat_df[["x", "y"]].itertuples(index=False, name=None), scale):
        reps = max(1, int(round(s * 5))) if weighted else 1  # cap at 5x per cell
        pts.extend([(float(x), float(y))] * reps)
    return pts


def build_team_heatmaps_and_ratings(
    player_rows: pd.DataFrame,
    heatmaps_by_player: Dict[str, pd.DataFrame],
) -> Dict[str, Dict]:
    """Group players by team into the ``{team: {heatmaps, ratings}}`` structure.

    ``player_rows`` must have ``[player, team, rating]`` (from
    ``scrape_player_league_stats``). ``heatmaps_by_player`` maps player name ->
    a heatmap DataFrame (``[x, y, count]``) from ``scrape_player_season_heatmap``.

    Returns ``{team_name: {"heatmaps": {player: [(x,y)..]}, "ratings": {player: r}}}``
    ready to pass to ``factor_one.matchup_advantage_factor``.
    """
    out: Dict[str, Dict] = {}
    for _, r in player_rows.iterrows():
        team = str(r["team"])
        player = str(r["player"])
        rating = float(r["rating"]) if pd.notna(r.get("rating")) else np.nan
        hm = heatmaps_by_player.get(player)
        if hm is None or hm.empty or np.isnan(rating):
            continue
        pts = heatmap_points(hm)
        if not pts:
            continue
        bucket = out.setdefault(team, {"heatmaps": {}, "ratings": {}})
        bucket["heatmaps"][player] = pts
        bucket["ratings"][player] = rating
    return out
