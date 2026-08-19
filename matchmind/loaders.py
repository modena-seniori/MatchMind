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


def build_touch_map_events(
    heatmaps: pd.DataFrame,
    lineups: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Convert SofaScore per-player heatmaps into spatial-factor event rows.

    Touch maps show where players were active on the pitch — far richer than
    shot-only data.  Each ``{x, y, count}`` cell becomes a ``"Touch"`` event
    (classified as offensive by ``build_team_spatial_dominance``), repeated by
    ``count`` so that busy zones dominate the zone distribution.

    ``heatmaps`` must have ``[match_id, player_id, x, y, count]``.  If
    ``lineups`` is provided it must have ``[match_id, player_id, team_id]`` and
    is used to assign each player's touches to a team.  Otherwise ``heatmaps``
    must already contain a ``team_id`` column.

    Returns ``[match_id, team_id, action_type, x_coord, y_coord]``.
    """
    df = heatmaps.copy()
    need_hm = {"match_id", "player_id", "x", "y", "count"}
    missing_hm = need_hm - set(df.columns)
    if missing_hm:
        raise ValueError(f"heatmaps is missing columns {missing_hm}")

    if "team_id" not in df.columns:
        if lineups is None:
            raise ValueError("heatmaps needs a team_id column or a lineups frame")
        lu = lineups[["match_id", "player_id", "team_id"]].copy()
        df = df.merge(lu, on=["match_id", "player_id"], how="inner")

    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(1).astype(int).clip(lower=1)
    df = df.loc[df.index.repeat(df["count"])]

    df["action_type"] = "Touch"
    df = df.rename(columns={"x": "x_coord", "y": "y_coord"})
    return df[["match_id", "team_id", "action_type", "x_coord", "y_coord"]].reset_index(drop=True)


def _build_match_team_map(cache_dir: str) -> dict:
    """Build {match_id: {home: team_name, away: team_name}} from matches.json."""
    import json as _json
    matches_path = os.path.join(cache_dir, "matches.json")
    if not os.path.exists(matches_path):
        return {}
    try:
        matches = _json.loads(open(matches_path, encoding="utf-8").read())
    except (OSError, ValueError):
        return {}
    match_map = {}
    for m in matches:
        mid = m.get("id")
        if mid is None:
            continue
        match_map[int(mid)] = {
            "home": m.get("homeTeam", {}).get("name"),
            "away": m.get("awayTeam", {}).get("name"),
        }
    return match_map


def load_matches_from_sofascore_cache(cache_dir: str) -> pd.DataFrame:
    """Build a matches DataFrame from the SofaScore JSON cache.

    Returns ``[match_id, home_team, away_team, home_score, away_score,
    home_xG_actual, away_xG_actual]`` compatible with the pipeline.
    """
    import json as _json
    matches_path = os.path.join(cache_dir, "matches.json")
    empty = pd.DataFrame(columns=[
        "match_id", "home_team", "away_team",
        "home_score", "away_score", "home_xG_actual", "away_xG_actual",
    ])
    if not os.path.exists(matches_path):
        return empty
    try:
        matches = _json.loads(open(matches_path, encoding="utf-8").read())
    except (OSError, ValueError):
        return empty
    rows = []
    for m in matches:
        rows.append({
            "match_id": m.get("id"),
            "home_team": m.get("homeTeam", {}).get("name"),
            "away_team": m.get("awayTeam", {}).get("name"),
            "home_score": m.get("homeScore", {}).get("current")
                        if isinstance(m.get("homeScore"), dict) else m.get("homeScore"),
            "away_score": m.get("awayScore", {}).get("current")
                        if isinstance(m.get("awayScore"), dict) else m.get("awayScore"),
            "home_xG_actual": m.get("homeScore", {}).get("xg")
                             if isinstance(m.get("homeScore"), dict) else None,
            "away_xG_actual": m.get("awayScore", {}).get("xg")
                             if isinstance(m.get("awayScore"), dict) else None,
        })
    if not rows:
        return empty
    return pd.DataFrame(rows)


def load_touch_maps_from_sofascore_cache(
    cache_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read SofaScore JSON cache into touch-map + lineup DataFrames.

    The cache layout (from ``premier_league_sofascore_scraper.py``) is::

        {cache_dir}/
            matches.json
            lineups/{match_id}.json      -- raw lineup with home/away players
            heatmaps/{match_id}_{player_id}.json  -- per-starter heatmap

    Returns ``(heatmaps, lineups)`` where:

    - ``heatmaps`` has ``[match_id, player_id, x, y, count]``
    - ``lineups`` has ``[match_id, player_id, team_id]`` (team_id is the real
      team name resolved from matches.json)

    Both are empty DataFrames if the cache directory doesn't exist or has no
    heatmap files.
    """
    import json as _json

    cache = os.path.join(cache_dir)
    hm_dir = os.path.join(cache, "heatmaps")
    lu_dir = os.path.join(cache, "lineups")
    empty_hm = pd.DataFrame(columns=["match_id", "player_id", "x", "y", "count"])
    empty_lu = pd.DataFrame(columns=["match_id", "player_id", "team_id"])

    if not os.path.isdir(hm_dir) or not os.path.isdir(lu_dir):
        return empty_hm, empty_lu

    match_team_map = _build_match_team_map(cache_dir)

    lu_rows = []
    seen_lineups = set()
    for fname in sorted(os.listdir(lu_dir)):
        if not fname.endswith(".json"):
            continue
        match_id_str = fname[:-5]
        try:
            match_id = int(match_id_str)
        except ValueError:
            continue
        if match_id in seen_lineups:
            continue
        seen_lineups.add(match_id)

        lu_path = os.path.join(lu_dir, fname)
        try:
            lineup = _json.loads(open(lu_path, encoding="utf-8").read())
        except (OSError, ValueError):
            continue
        teams_for_match = match_team_map.get(match_id, {})
        for side in ("home", "away"):
            side_data = lineup.get(side, {})
            team_name = teams_for_match.get(side, side)
            for item in side_data.get("players", []):
                pid = item.get("player", {}).get("id")
                if pid is not None:
                    lu_rows.append({
                        "match_id": match_id,
                        "player_id": int(pid),
                        "team_id": str(team_name),
                    })

    hm_rows = []
    for fname in sorted(os.listdir(hm_dir)):
        if not fname.endswith(".json"):
            continue
        base = fname[:-5]
        parts = base.split("_", 1)
        if len(parts) != 2:
            continue
        match_id_str, player_id_str = parts
        try:
            match_id = int(match_id_str)
            player_id = int(player_id_str)
        except ValueError:
            continue

        hm_path = os.path.join(hm_dir, fname)
        try:
            hm_data = _json.loads(open(hm_path, encoding="utf-8").read())
        except (OSError, ValueError):
            continue
        points = hm_data.get("heatmap", [])
        if not isinstance(points, list):
            continue
        for pt in points:
            if isinstance(pt, dict) and "x" in pt and "y" in pt:
                hm_rows.append({
                    "match_id": match_id,
                    "player_id": player_id,
                    "x": float(pt["x"]),
                    "y": float(pt["y"]),
                    "count": int(pt.get("count", 1)),
                })

    if not hm_rows:
        return empty_hm, empty_lu

    heatmaps = pd.DataFrame(hm_rows).drop_duplicates()
    lineups = pd.DataFrame(lu_rows).drop_duplicates() if lu_rows else empty_lu
    return heatmaps, lineups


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
# Squad depth factor
# ---------------------------------------------------------------------------
def build_squad_depth(player_stats: pd.DataFrame) -> pd.DataFrame:
    """Per-team squad depth from season-level player ratings.

    ``player_stats`` must have ``[player, team, rating]``.  For each team the
    top-11 rated players are treated as the starting XI proxy; the remaining
    rated players form the bench.  ``depth_gap = starters_avg - bench_avg``:
    a smaller gap means the bench is close to the starters (deeper squad).

    Returns ``[team, depth_gap]``.
    """
    df = player_stats.dropna(subset=["team", "rating"]).copy()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating"])

    rows = []
    for team, group in df.groupby("team"):
        ratings = group["rating"].sort_values(ascending=False).to_numpy(float)
        if len(ratings) < 11:
            continue
        starters = ratings[:11]
        bench = ratings[11:]
        if len(bench) == 0:
            continue
        rows.append({
            "team": team,
            "depth_gap": float(starters.mean() - bench.mean()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Home / away form factor
# ---------------------------------------------------------------------------
def build_home_away_form(
    matches: pd.DataFrame,
    window: int = 10,
) -> pd.DataFrame:
    """Rolling home/away points-per-game for each team, leakage-free.

    ``matches`` must have ``[match_id, home_team, away_team, home_score,
    away_score]`` and be ordered by ``match_id`` (chronological).

    For each match, looks at each team's last ``window`` matches at that venue
    (home or away) strictly before the current match.  Returns
    ``[match_id, home_team_home_ppg, away_team_away_ppg]``.  Teams with fewer
    than 3 qualifying matches get a neutral 1.0 (roughly league-average PPG).
    """
    df = matches.sort_values("match_id").reset_index(drop=True)
    match_ids = df["match_id"].tolist()

    home_history: dict[str, list[float]] = {}
    away_history: dict[str, list[float]] = {}

    rows = []
    for _, m in df.iterrows():
        mid = m["match_id"]
        ht = str(m["home_team"])
        at = str(m["away_team"])
        hs = int(m["home_score"])
        as_ = int(m["away_score"])

        h_pts = 3 if hs > as_ else (1 if hs == as_ else 0)
        a_pts = 3 if as_ > hs else (1 if hs == as_ else 0)

        h_ppg = _rolling_ppg(home_history.get(ht, []), window)
        a_ppg = _rolling_ppg(away_history.get(at, []), window)

        rows.append({
            "match_id": mid,
            "home_team_home_ppg": h_ppg,
            "away_team_away_ppg": a_ppg,
        })

        home_history.setdefault(ht, []).append(h_pts)
        away_history.setdefault(at, []).append(a_pts)

    return pd.DataFrame(rows)


def _rolling_ppg(history: list[float], window: int) -> float:
    """Mean of the last ``window`` entries, or 1.0 if fewer than 3."""
    if len(history) < 3:
        return 1.0
    recent = history[-window:]
    return float(sum(recent) / len(recent))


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
