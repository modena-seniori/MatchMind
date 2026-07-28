#!/usr/bin/env python3
"""Offline Premier League walk-forward backtest for MatchMind Factor One.

This module never calls the network.  It consumes a completed SofaScore cache:

    matches.json
    lineups/{match_id}.json
    heatmaps/{match_id}_{player_id}.json

The target-match lineup response contains post-match statistics, so the
prediction path immediately sanitizes it to announced starter identity and
position only.  The target match's rating, minutes, and heatmap are read only
after every match with the same kickoff has been predicted.

Default evaluation is rounds 11--38.  Rounds 1--10 are warm-up history.  Player
ratings and per-match-normalized heatmaps are weighted by minutes and a
180-day half-life, then shrunk toward team-position/global-position templates
until 450 effective minutes.  Every player is represented by exactly 120
equal-mass points on a 14 x 10 grid over a 105 m x 68 m pitch.

The script calls the original ``factor_one.py`` without modifying it and
compares its score with the rating-only baseline:

    2 * (mean(home starting-XI rating) - mean(away starting-XI rating))

Run:

    python premier_league_factor_one_backtest.py

Pure helpers are intentionally public so they can be unit tested separately.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = (
    SCRIPT_DIR / "data_cache" / "sofascore_premier_league" / "25_26"
)
DEFAULT_OUTPUT_DIR = (
    SCRIPT_DIR / "results" / "premier_league_2025_26_factor_one"
)
DEFAULT_FACTOR_ONE = SCRIPT_DIR / "factor_one.py"


def display_path(path: Path) -> str:
    """Prefer a portable project-relative path in generated metadata."""

    resolved = path.resolve()
    try:
        return str(resolved.relative_to(SCRIPT_DIR))
    except ValueError:
        return str(resolved)

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
GRID_X = 14
GRID_Y = 10
HEATMAP_POINT_COUNT = 120
HALF_LIFE_DAYS = 180.0
SHRINK_MINUTES = 450.0
DRAW_THRESHOLD = 0.10
NEUTRAL_RATING = 6.0
POSITION_GROUPS = ("GK", "DEF", "MID", "FWD", "UNKNOWN")


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _as_float(value: Any, default: float | None = None) -> float | None:
    if _is_finite_number(value):
        return float(value)
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return default
    return converted if math.isfinite(converted) else default


def _timestamp_from_mapping(row: Mapping[str, Any]) -> int:
    value = row.get("start_timestamp", row.get("startTimestamp"))
    if value is None:
        raise KeyError("Match record has neither start_timestamp nor startTimestamp")
    return int(value)


def utc_iso(timestamp: int | float | None) -> str:
    if timestamp is None:
        return ""
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat()


def sofascore_xy_to_metres(x: float, y: float) -> tuple[float, float]:
    """Convert SofaScore's 0--100 coordinates to a 105 m x 68 m pitch."""

    x_value = _as_float(x)
    y_value = _as_float(y)
    if x_value is None or y_value is None:
        raise ValueError(f"Invalid SofaScore coordinate: ({x!r}, {y!r})")
    x_clipped = min(100.0, max(0.0, x_value))
    y_clipped = min(100.0, max(0.0, y_value))
    return (
        x_clipped / 100.0 * PITCH_LENGTH_M,
        y_clipped / 100.0 * PITCH_WIDTH_M,
    )


def _heatmap_cells(
    heatmap: Sequence[Mapping[str, Any]],
) -> list[tuple[float, float, float]]:
    """Return valid metre coordinates plus non-negative cell mass."""

    cells: list[tuple[float, float, float]] = []
    for point in heatmap:
        if not isinstance(point, Mapping):
            continue
        try:
            x_m, y_m = sofascore_xy_to_metres(point.get("x"), point.get("y"))
        except ValueError:
            continue
        count = _as_float(point.get("count", 1.0), 1.0)
        if count is None or count <= 0:
            continue
        cells.append((x_m, y_m, float(count)))
    return cells


def sofascore_heatmap_to_equal_mass_points(
    heatmap: Sequence[Mapping[str, Any]], point_count: int = HEATMAP_POINT_COUNT
) -> list[tuple[float, float]]:
    """Convert repeated touches or counted cells to a fixed deterministic budget.

    This public helper keeps the original coordinates.  The production
    backtest first grids each historical match with
    :func:`sofascore_heatmap_to_density`, then uses
    :func:`density_to_equal_mass_points`.
    """

    if point_count <= 0:
        raise ValueError("point_count must be positive")
    cells = _heatmap_cells(heatmap)
    if not cells:
        raise ValueError("Cannot sample an empty SofaScore heatmap")
    weights = np.asarray([cell[2] for cell in cells], dtype=float)
    weights /= weights.sum()
    cdf = np.cumsum(weights)
    quantiles = (np.arange(point_count, dtype=float) + 0.5) / point_count
    indices = np.searchsorted(cdf, quantiles, side="left")
    return [(float(cells[index][0]), float(cells[index][1])) for index in indices]


def sofascore_heatmap_to_density(
    heatmap: Sequence[Mapping[str, Any]],
    grid_x: int = GRID_X,
    grid_y: int = GRID_Y,
) -> np.ndarray | None:
    """Grid and normalize one historical match heatmap.

    Normalizing each match before historical aggregation prevents a high-touch
    match from receiving more spatial weight solely because it contains more
    raw points.
    """

    if grid_x <= 0 or grid_y <= 0:
        raise ValueError("grid dimensions must be positive")
    density = np.zeros((grid_x, grid_y), dtype=float)
    for x_m, y_m, count in _heatmap_cells(heatmap):
        x_bin = min(grid_x - 1, max(0, int(x_m / PITCH_LENGTH_M * grid_x)))
        y_bin = min(grid_y - 1, max(0, int(y_m / PITCH_WIDTH_M * grid_y)))
        density[x_bin, y_bin] += count
    total = float(density.sum())
    if total <= 0:
        return None
    return density / total


def density_to_equal_mass_points(
    density: np.ndarray, point_count: int = HEATMAP_POINT_COUNT
) -> list[tuple[float, float]]:
    """Represent a normalized grid by deterministic equal-mass cell centres."""

    if point_count <= 0:
        raise ValueError("point_count must be positive")
    values = np.asarray(density, dtype=float)
    if values.ndim != 2:
        raise ValueError("density must be a two-dimensional array")
    probabilities = np.maximum(values.reshape(-1), 0.0)
    total = float(probabilities.sum())
    if total <= 0:
        raise ValueError("Cannot sample an empty density")
    probabilities /= total
    cdf = np.cumsum(probabilities)
    quantiles = (np.arange(point_count, dtype=float) + 0.5) / point_count
    flat_indices = np.searchsorted(cdf, quantiles, side="left")
    grid_x, grid_y = values.shape
    result: list[tuple[float, float]] = []
    for flat_index in flat_indices:
        x_bin = int(flat_index) // grid_y
        y_bin = int(flat_index) % grid_y
        result.append(
            (
                (x_bin + 0.5) * PITCH_LENGTH_M / grid_x,
                (y_bin + 0.5) * PITCH_WIDTH_M / grid_y,
            )
        )
    return result


def position_group(value: Any) -> str:
    """Map SofaScore's position code/name to MatchMind's broad groups."""

    text = str(value or "").strip().upper()
    if text in {"G", "GK"} or "GOALKEEP" in text:
        return "GK"
    if text in {"D", "DEF"} or any(
        word in text for word in ("BACK", "DEFEND", "SWEEPER")
    ):
        return "DEF"
    if text in {"M", "MID"} or "MIDFIELD" in text:
        return "MID"
    if text in {"F", "FW", "FWD"} or any(
        word in text for word in ("FORWARD", "STRIKER", "WING")
    ):
        return "FWD"
    return "UNKNOWN"


def generic_position_density(
    group: str, grid_x: int = GRID_X, grid_y: int = GRID_Y
) -> np.ndarray:
    """Return a neutral, normalized tactical prior for a position group."""

    centres = {
        "GK": (7.5, 34.0, 8.0, 15.0),
        "DEF": (29.0, 34.0, 14.0, 23.0),
        "MID": (53.0, 34.0, 18.0, 25.0),
        "FWD": (82.0, 34.0, 15.0, 23.0),
        "UNKNOWN": (52.5, 34.0, 24.0, 27.0),
    }
    centre_x, centre_y, sigma_x, sigma_y = centres.get(
        group, centres["UNKNOWN"]
    )
    x = (np.arange(grid_x, dtype=float) + 0.5) * PITCH_LENGTH_M / grid_x
    y = (np.arange(grid_y, dtype=float) + 0.5) * PITCH_WIDTH_M / grid_y
    xx, yy = np.meshgrid(x, y, indexing="ij")
    density = np.exp(
        -0.5
        * (
            ((xx - centre_x) / sigma_x) ** 2
            + ((yy - centre_y) / sigma_y) ** 2
        )
    )
    return density / density.sum()


def recency_weight(
    source_timestamp: int | float,
    cutoff_timestamp: int | float,
    half_life_days: float = HALF_LIFE_DAYS,
) -> float:
    """Exponential time decay with a specified half-life."""

    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    age_seconds = float(cutoff_timestamp) - float(source_timestamp)
    if age_seconds < 0:
        raise ValueError("source timestamp is after cutoff")
    age_days = age_seconds / 86400.0
    return math.exp(-math.log(2.0) * age_days / half_life_days)


def group_matches_by_kickoff(
    matches: Sequence[Mapping[str, Any]],
) -> list[list[Mapping[str, Any]]]:
    """Sort matches and group every identical kickoff into one immutable batch."""

    ordered = sorted(
        matches,
        key=lambda match: (
            _timestamp_from_mapping(match),
            int(match.get("id", match.get("match_id", 0))),
        ),
    )
    batches: list[list[Mapping[str, Any]]] = []
    for match in ordered:
        kickoff = _timestamp_from_mapping(match)
        if not batches or _timestamp_from_mapping(batches[-1][0]) != kickoff:
            batches.append([])
        batches[-1].append(match)
    return batches


def _empty_aggregate(grid_x: int, grid_y: int) -> dict[str, Any]:
    return {
        "rating": None,
        "density": None,
        "raw_minutes": 0.0,
        "effective_minutes": 0.0,
        "rating_effective_minutes": 0.0,
        "density_effective_minutes": 0.0,
        "observation_count": 0,
        "match_ids": [],
        "rating_match_ids": [],
        "density_match_ids": [],
        "max_source_timestamp": None,
        "rating_max_source_timestamp": None,
        "density_max_source_timestamp": None,
        "grid_shape": (grid_x, grid_y),
    }


def aggregate_observations(
    observations: Sequence[Mapping[str, Any]],
    cutoff_timestamp: int,
    *,
    half_life_days: float = HALF_LIFE_DAYS,
    grid_x: int = GRID_X,
    grid_y: int = GRID_Y,
) -> dict[str, Any]:
    """Aggregate historical player/template observations strictly before cutoff."""

    if not observations:
        return _empty_aggregate(grid_x, grid_y)

    rating_sum = 0.0
    rating_weight_sum = 0.0
    density_sum = np.zeros((grid_x, grid_y), dtype=float)
    density_weight_sum = 0.0
    raw_minutes = 0.0
    effective_minutes = 0.0
    match_ids: set[int] = set()
    rating_match_ids: set[int] = set()
    density_match_ids: set[int] = set()
    max_source: int | None = None
    rating_max_source: int | None = None
    density_max_source: int | None = None
    observation_count = 0

    for observation in observations:
        source_timestamp = int(observation["start_timestamp"])
        if source_timestamp >= cutoff_timestamp:
            continue
        minutes = _as_float(observation.get("minutes"), 0.0) or 0.0
        if minutes <= 0:
            continue
        decay = recency_weight(source_timestamp, cutoff_timestamp, half_life_days)
        weight = minutes * decay
        match_id = int(observation["match_id"])
        raw_minutes += minutes
        effective_minutes += weight
        match_ids.add(match_id)
        observation_count += 1
        max_source = source_timestamp if max_source is None else max(
            max_source, source_timestamp
        )

        rating = _as_float(observation.get("rating"))
        if rating is not None:
            rating_sum += rating * weight
            rating_weight_sum += weight
            rating_match_ids.add(match_id)
            rating_max_source = (
                source_timestamp
                if rating_max_source is None
                else max(rating_max_source, source_timestamp)
            )

        density = observation.get("density")
        if density is not None:
            values = np.asarray(density, dtype=float)
            if values.shape != (grid_x, grid_y):
                raise ValueError(
                    f"Unexpected density shape {values.shape}; "
                    f"expected {(grid_x, grid_y)}"
                )
            density_total = float(values.sum())
            if density_total > 0:
                density_sum += values / density_total * weight
                density_weight_sum += weight
                density_match_ids.add(match_id)
                density_max_source = (
                    source_timestamp
                    if density_max_source is None
                    else max(density_max_source, source_timestamp)
                )

    result = _empty_aggregate(grid_x, grid_y)
    result.update(
        {
            "rating": (
                rating_sum / rating_weight_sum if rating_weight_sum > 0 else None
            ),
            "density": (
                density_sum / density_weight_sum
                if density_weight_sum > 0
                else None
            ),
            "raw_minutes": float(raw_minutes),
            "effective_minutes": float(effective_minutes),
            "rating_effective_minutes": float(rating_weight_sum),
            "density_effective_minutes": float(density_weight_sum),
            "observation_count": observation_count,
            "match_ids": sorted(match_ids),
            "rating_match_ids": sorted(rating_match_ids),
            "density_match_ids": sorted(density_match_ids),
            "max_source_timestamp": max_source,
            "rating_max_source_timestamp": rating_max_source,
            "density_max_source_timestamp": density_max_source,
        }
    )
    return result


def build_template_index(
    history: Sequence[Mapping[str, Any]],
    cutoff_timestamp: int,
    *,
    half_life_days: float = HALF_LIFE_DAYS,
    grid_x: int = GRID_X,
    grid_y: int = GRID_Y,
) -> dict[str, Any]:
    """Build leakage-safe team-position and global-position fallback profiles."""

    team_position_groups: dict[
        tuple[int, str], list[Mapping[str, Any]]
    ] = defaultdict(list)
    global_position_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for observation in history:
        if int(observation["start_timestamp"]) >= cutoff_timestamp:
            continue
        group = position_group(observation.get("position_group"))
        team_id = int(observation["team_id"])
        team_position_groups[(team_id, group)].append(observation)
        global_position_groups[group].append(observation)

    team_position = {
        key: aggregate_observations(
            values,
            cutoff_timestamp,
            half_life_days=half_life_days,
            grid_x=grid_x,
            grid_y=grid_y,
        )
        for key, values in team_position_groups.items()
    }
    global_position = {
        group: aggregate_observations(
            global_position_groups.get(group, []),
            cutoff_timestamp,
            half_life_days=half_life_days,
            grid_x=grid_x,
            grid_y=grid_y,
        )
        for group in POSITION_GROUPS
        if global_position_groups.get(group)
    }
    return {
        "team_position": team_position,
        "global_position": global_position,
        "cutoff_timestamp": cutoff_timestamp,
    }


def _choose_fallback(
    component: str,
    team_id: int,
    group: str,
    templates: Mapping[str, Any],
    *,
    grid_x: int,
    grid_y: int,
) -> tuple[Any, str, list[int], int | None]:
    """Choose the first available team-position/global-position component."""

    if component not in {"rating", "density"}:
        raise ValueError("component must be rating or density")
    effective_key = f"{component}_effective_minutes"
    ids_key = f"{component}_match_ids"
    max_key = f"{component}_max_source_timestamp"
    candidates = (
        (
            templates.get("team_position", {}).get((team_id, group)),
            "team_position",
        ),
        (
            templates.get("global_position", {}).get(group),
            "global_position",
        ),
        (
            templates.get("global_position", {}).get("UNKNOWN"),
            "global_position_unknown",
        ),
    )
    for template, label in candidates:
        if template and float(template.get(effective_key, 0.0)) > 0:
            value = template.get(component)
            if value is not None:
                return (
                    value,
                    label,
                    list(template.get(ids_key, [])),
                    template.get(max_key),
                )
    if component == "rating":
        return NEUTRAL_RATING, "neutral_rating", [], None
    return (
        generic_position_density(group, grid_x, grid_y),
        "generic_position",
        [],
        None,
    )


def build_player_profile(
    starter: Mapping[str, Any],
    target_match_id: int,
    cutoff_timestamp: int,
    history_by_player: Mapping[int, Sequence[Mapping[str, Any]]],
    templates: Mapping[str, Any],
    *,
    half_life_days: float = HALF_LIFE_DAYS,
    shrink_minutes: float = SHRINK_MINUTES,
    heatmap_point_count: int = HEATMAP_POINT_COUNT,
    grid_x: int = GRID_X,
    grid_y: int = GRID_Y,
) -> tuple[dict[str, Any], list[tuple[float, float]]]:
    """Build one strictly pre-match player rating and spatial profile."""

    if shrink_minutes <= 0:
        raise ValueError("shrink_minutes must be positive")
    player_id = int(starter["player_id"])
    team_id = int(starter["team_id"])
    group = position_group(starter.get("position_group", starter.get("position")))
    direct_observations = list(history_by_player.get(player_id, []))
    direct = aggregate_observations(
        direct_observations,
        cutoff_timestamp,
        half_life_days=half_life_days,
        grid_x=grid_x,
        grid_y=grid_y,
    )

    fallback_rating, rating_fallback_label, rating_template_ids, rating_template_max = (
        _choose_fallback(
            "rating",
            team_id,
            group,
            templates,
            grid_x=grid_x,
            grid_y=grid_y,
        )
    )
    (
        fallback_density,
        density_fallback_label,
        density_template_ids,
        density_template_max,
    ) = _choose_fallback(
        "density",
        team_id,
        group,
        templates,
        grid_x=grid_x,
        grid_y=grid_y,
    )

    rating_effective = float(direct["rating_effective_minutes"])
    density_effective = float(direct["density_effective_minutes"])
    rating_alpha = min(1.0, max(0.0, rating_effective / shrink_minutes))
    density_alpha = min(1.0, max(0.0, density_effective / shrink_minutes))

    direct_rating = (
        float(direct["rating"])
        if direct["rating"] is not None
        else float(fallback_rating)
    )
    final_rating = (
        rating_alpha * direct_rating
        + (1.0 - rating_alpha) * float(fallback_rating)
    )

    direct_density = (
        np.asarray(direct["density"], dtype=float)
        if direct["density"] is not None
        else np.asarray(fallback_density, dtype=float)
    )
    final_density = (
        density_alpha * direct_density
        + (1.0 - density_alpha) * np.asarray(fallback_density, dtype=float)
    )
    density_total = float(final_density.sum())
    if density_total <= 0:
        final_density = generic_position_density(group, grid_x, grid_y)
    else:
        final_density /= density_total

    used_source_ids = set(direct["rating_match_ids"]) | set(
        direct["density_match_ids"]
    )
    used_source_timestamps = [
        value
        for value in (
            direct.get("rating_max_source_timestamp"),
            direct.get("density_max_source_timestamp"),
        )
        if value is not None
    ]
    used_template_ids: set[int] = set()
    if rating_alpha < 1.0:
        used_template_ids.update(rating_template_ids)
        if rating_template_max is not None:
            used_source_timestamps.append(int(rating_template_max))
    if density_alpha < 1.0:
        used_template_ids.update(density_template_ids)
        if density_template_max is not None:
            used_source_timestamps.append(int(density_template_max))
    used_source_ids.update(used_template_ids)
    max_source_timestamp = max(used_source_timestamps, default=None)

    strict_target_absent = target_match_id not in used_source_ids
    strict_before_cutoff = (
        max_source_timestamp is None or max_source_timestamp < cutoff_timestamp
    )
    if not strict_target_absent or not strict_before_cutoff:
        raise AssertionError(
            f"Leakage in profile for player {player_id}, target {target_match_id}"
        )

    profile = {
        "match_id": target_match_id,
        "start_timestamp": cutoff_timestamp,
        "cutoff_utc": utc_iso(cutoff_timestamp),
        "team_id": team_id,
        "team": starter.get("team_name", ""),
        "player_id": player_id,
        "player_name": starter.get("player_name", str(player_id)),
        "position_group": group,
        "rating": float(final_rating),
        "history_match_count": len(direct["match_ids"]),
        "rating_history_match_count": len(direct["rating_match_ids"]),
        "heatmap_history_match_count": len(direct["density_match_ids"]),
        "history_minutes": float(direct["raw_minutes"]),
        "effective_history_minutes": float(direct["effective_minutes"]),
        "rating_effective_minutes": rating_effective,
        "heatmap_effective_minutes": density_effective,
        "rating_alpha": rating_alpha,
        "heatmap_alpha": density_alpha,
        "rating_fallback_source": rating_fallback_label,
        "heatmap_fallback_source": density_fallback_label,
        "rating_imputed": rating_alpha < 1.0,
        "heatmap_imputed": density_alpha < 1.0,
        "direct_source_match_ids": "|".join(
            str(value) for value in direct["match_ids"]
        ),
        "template_source_match_ids": "|".join(
            str(value) for value in sorted(used_template_ids)
        ),
        "source_match_ids": "|".join(
            str(value) for value in sorted(used_source_ids)
        ),
        "source_match_count": len(used_source_ids),
        "max_source_timestamp": max_source_timestamp,
        "max_source_utc": utc_iso(max_source_timestamp),
        "heatmap_point_count": heatmap_point_count,
        "strict_target_absent": strict_target_absent,
        "strict_sources_before_cutoff": strict_before_cutoff,
    }
    points = density_to_equal_mass_points(final_density, heatmap_point_count)
    return profile, points


def _record_starters(record: Mapping[str, Any], team_id: int) -> list[dict[str, Any]]:
    starters: list[dict[str, Any]] = []
    for player in record.get("players", []):
        if not bool(player.get("starter")) or int(player["team_id"]) != team_id:
            continue
        starters.append(
            {
                "player_id": int(player["player_id"]),
                "player_name": player.get("player_name", str(player["player_id"])),
                "team_id": team_id,
                "team_name": player.get("team_name", str(team_id)),
                "position_group": position_group(
                    player.get("position_group", player.get("position"))
                ),
            }
        )
    return starters


def observations_from_record(
    record: Mapping[str, Any],
    *,
    grid_x: int = GRID_X,
    grid_y: int = GRID_Y,
) -> list[dict[str, Any]]:
    """Convert a normalized, now-completed record into future history."""

    match_id = int(record.get("match_id", record.get("id")))
    kickoff = _timestamp_from_mapping(record)
    matchweek = int(record.get("matchweek", record.get("round", 0)) or 0)
    observations: list[dict[str, Any]] = []
    for player in record.get("players", []):
        minutes = _as_float(player.get("minutes"), 0.0) or 0.0
        if minutes <= 0:
            continue
        rating = _as_float(player.get("rating"))
        raw_heatmap = player.get("heatmap")
        density = (
            sofascore_heatmap_to_density(raw_heatmap, grid_x, grid_y)
            if isinstance(raw_heatmap, Sequence)
            and not isinstance(raw_heatmap, (str, bytes))
            else None
        )
        if rating is None and density is None:
            continue
        observations.append(
            {
                "match_id": match_id,
                "start_timestamp": kickoff,
                "matchweek": matchweek,
                "player_id": int(player["player_id"]),
                "player_name": player.get("player_name", str(player["player_id"])),
                "team_id": int(player["team_id"]),
                "team_name": player.get("team_name", str(player["team_id"])),
                "position_group": position_group(
                    player.get("position_group", player.get("position"))
                ),
                "minutes": minutes,
                "rating": rating,
                "density": density,
                "raw_heatmap_points": len(raw_heatmap)
                if isinstance(raw_heatmap, Sequence)
                and not isinstance(raw_heatmap, (str, bytes))
                else 0,
            }
        )
    return observations


def _direct_history_ready(
    starters: Sequence[Mapping[str, Any]],
    history_by_player: Mapping[int, Sequence[Mapping[str, Any]]],
    minimum_history_matches: int,
) -> bool:
    if minimum_history_matches <= 0:
        return True
    for starter in starters:
        observations = history_by_player.get(int(starter["player_id"]), [])
        match_count = len({int(row["match_id"]) for row in observations})
        if match_count < minimum_history_matches:
            return False
    return True


def run_walk_forward_records(
    records: Sequence[Mapping[str, Any]],
    *,
    factor_func: Callable[..., Mapping[str, Any]],
    heatmap_point_count: int = HEATMAP_POINT_COUNT,
    minimum_history_matches: int = 0,
) -> list[dict[str, Any]]:
    """Pure walk-forward core for normalized in-memory records.

    Starter identity from the target record is used before prediction.  Target
    ratings and heatmaps are appended only after the entire same-kickoff batch
    has been predicted.  This function performs no file or network I/O.
    """

    history: list[dict[str, Any]] = []
    history_by_player: dict[int, list[dict[str, Any]]] = defaultdict(list)
    output: list[dict[str, Any]] = []

    for batch in group_matches_by_kickoff(records):
        cutoff = _timestamp_from_mapping(batch[0])
        templates = build_template_index(history, cutoff)
        pending_rows: list[dict[str, Any]] = []

        for record in batch:
            match_id = int(record.get("match_id", record.get("id")))
            home_team_id = int(record["home_team_id"])
            away_team_id = int(record["away_team_id"])
            home_starters = _record_starters(record, home_team_id)
            away_starters = _record_starters(record, away_team_id)
            all_starters = [*home_starters, *away_starters]
            if not home_starters or not away_starters:
                continue
            if not _direct_history_ready(
                all_starters, history_by_player, minimum_history_matches
            ):
                continue

            profiles: dict[int, dict[str, Any]] = {}
            heatmaps: dict[int, list[tuple[float, float]]] = {}
            for starter in all_starters:
                profile, points = build_player_profile(
                    starter,
                    match_id,
                    cutoff,
                    history_by_player,
                    templates,
                    heatmap_point_count=heatmap_point_count,
                )
                player_id = int(starter["player_id"])
                profiles[player_id] = profile
                heatmaps[player_id] = points

            home_ids = [int(row["player_id"]) for row in home_starters]
            away_ids = [int(row["player_id"]) for row in away_starters]
            home_heatmaps = {
                str(player_id): heatmaps[player_id] for player_id in home_ids
            }
            away_heatmaps = {
                str(player_id): [
                    (PITCH_LENGTH_M - x, PITCH_WIDTH_M - y)
                    for x, y in heatmaps[player_id]
                ]
                for player_id in away_ids
            }
            home_ratings = {
                str(player_id): float(profiles[player_id]["rating"])
                for player_id in home_ids
            }
            away_ratings = {
                str(player_id): float(profiles[player_id]["rating"])
                for player_id in away_ids
            }
            factor = factor_func(
                home_heatmaps,
                home_ratings,
                away_heatmaps,
                away_ratings,
                R=5.0,
                mode="sketch",
                aggregate="exposure",
            )
            factor_score = float(factor["final_factor_score"])
            baseline_score = 2.0 * (
                statistics.fmean(home_ratings.values())
                - statistics.fmean(away_ratings.values())
            )
            source_ids = sorted(
                {
                    int(value)
                    for profile in profiles.values()
                    for value in str(profile["source_match_ids"]).split("|")
                    if value
                }
            )
            max_source = max(
                (
                    int(profile["max_source_timestamp"])
                    for profile in profiles.values()
                    if profile["max_source_timestamp"] is not None
                ),
                default=None,
            )
            if match_id in source_ids or (
                max_source is not None and max_source >= cutoff
            ):
                raise AssertionError(f"Walk-forward leakage for match {match_id}")
            pending_rows.append(
                {
                    "match_id": match_id,
                    "start_timestamp": cutoff,
                    "startTimestamp": cutoff,
                    "factor_one_score": factor_score,
                    "baseline_score": baseline_score,
                    "spatial_delta": factor_score - baseline_score,
                    "source_match_ids": source_ids,
                    "max_source_timestamp": max_source,
                }
            )

        # The history mutation boundary is deliberately after all predictions.
        output.extend(pending_rows)
        for record in batch:
            for observation in observations_from_record(record):
                history.append(observation)
                history_by_player[int(observation["player_id"])].append(observation)

    return output


def sanitize_announced_starters(
    lineup_response: Mapping[str, Any],
    side: str,
    team_id: int,
    team_name: str,
) -> list[dict[str, Any]]:
    """Extract target starter identity/position without touching statistics."""

    if side not in {"home", "away"}:
        raise ValueError("side must be home or away")
    players = lineup_response.get(side, {}).get("players", [])
    starters: list[dict[str, Any]] = []
    for item in players:
        if item.get("substitute") is not False:
            continue
        player = item.get("player") or {}
        player_id = player.get("id")
        if player_id is None:
            continue
        starters.append(
            {
                "player_id": int(player_id),
                "player_name": str(
                    player.get("name") or player.get("shortName") or player_id
                ),
                "team_id": int(team_id),
                "team_name": team_name,
                "position_group": position_group(
                    item.get("position") or player.get("position")
                ),
            }
        )
    if len(starters) != 11:
        raise ValueError(
            f"Expected 11 announced {side} starters for team {team_id}; "
            f"found {len(starters)}"
        )
    if len({row["player_id"] for row in starters}) != 11:
        raise ValueError(f"Duplicate {side} starter for team {team_id}")
    return starters


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_cached_heatmap(
    path: Path, grid_x: int = GRID_X, grid_y: int = GRID_Y
) -> tuple[np.ndarray | None, int, str]:
    if not path.exists():
        return None, 0, "missing"
    try:
        payload = _load_json(path)
    except (OSError, json.JSONDecodeError):
        return None, 0, "invalid"
    heatmap = payload.get("heatmap", []) if isinstance(payload, Mapping) else []
    if not isinstance(heatmap, list):
        return None, 0, "invalid"
    density = sofascore_heatmap_to_density(heatmap, grid_x, grid_y)
    return density, len(heatmap), "ok" if density is not None else "empty"


def cached_match_observations(
    public_match: Mapping[str, Any],
    lineup_response: Mapping[str, Any],
    heatmap_dir: Path,
    *,
    grid_x: int = GRID_X,
    grid_y: int = GRID_Y,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read a completed cached match after its batch prediction boundary."""

    match_id = int(public_match["match_id"])
    kickoff = int(public_match["start_timestamp"])
    matchweek = int(public_match["matchweek"])
    team_names = {
        int(public_match["home_team_id"]): str(public_match["home_team"]),
        int(public_match["away_team_id"]): str(public_match["away_team"]),
    }
    observations: list[dict[str, Any]] = []
    heatmap_status_counts: dict[str, int] = defaultdict(int)

    for side in ("home", "away"):
        for item in lineup_response.get(side, {}).get("players", []):
            player = item.get("player") or {}
            player_id = player.get("id")
            team_id = item.get("teamId")
            if player_id is None or team_id is None:
                continue
            statistics_payload = item.get("statistics") or {}
            minutes = _as_float(statistics_payload.get("minutesPlayed"), 0.0) or 0.0
            if minutes <= 0:
                continue
            rating = _as_float(statistics_payload.get("rating"))
            heatmap_path = heatmap_dir / f"{match_id}_{int(player_id)}.json"
            density, raw_point_count, heatmap_status = _load_cached_heatmap(
                heatmap_path, grid_x, grid_y
            )
            heatmap_status_counts[heatmap_status] += 1
            if rating is None and density is None:
                continue
            observations.append(
                {
                    "match_id": match_id,
                    "start_timestamp": kickoff,
                    "matchweek": matchweek,
                    "player_id": int(player_id),
                    "player_name": str(
                        player.get("name")
                        or player.get("shortName")
                        or player_id
                    ),
                    "team_id": int(team_id),
                    "team_name": team_names.get(int(team_id), str(team_id)),
                    "position_group": position_group(
                        item.get("position") or player.get("position")
                    ),
                    "minutes": minutes,
                    "rating": rating,
                    "density": density,
                    "raw_heatmap_points": raw_point_count,
                    "heatmap_cache_status": heatmap_status,
                }
            )
    return observations, dict(heatmap_status_counts)


def public_match_view(match: Mapping[str, Any]) -> dict[str, Any]:
    """Strip a SofaScore match down to fields allowed before prediction."""

    return {
        "match_id": int(match["id"]),
        "start_timestamp": int(match["startTimestamp"]),
        "kickoff_utc": utc_iso(int(match["startTimestamp"])),
        "matchweek": int(match.get("roundInfo", {}).get("round", 0)),
        "status": str(match.get("status", {}).get("type", "")),
        "home_team_id": int(match["homeTeam"]["id"]),
        "home_team": str(match["homeTeam"]["name"]),
        "away_team_id": int(match["awayTeam"]["id"]),
        "away_team": str(match["awayTeam"]["name"]),
    }


def _normal_time_score(match: Mapping[str, Any], side: str) -> int:
    score = match.get(f"{side}Score", {})
    value = score.get("normaltime", score.get("current"))
    if value is None:
        raise ValueError(f"No normal-time {side} score for match {match.get('id')}")
    return int(value)


def outcome_from_goal_difference(goal_difference: float) -> str:
    if goal_difference > 0:
        return "Home"
    if goal_difference < 0:
        return "Away"
    return "Draw"


def threshold_outcome(score: float, threshold: float = DRAW_THRESHOLD) -> str:
    if score > threshold:
        return "Home"
    if score < -threshold:
        return "Away"
    return "Draw"


def sign_outcome(score: float) -> str:
    return outcome_from_goal_difference(score)


def load_matchup_advantage_factor(path: Path) -> Callable[..., Mapping[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Factor One module not found: {path}")
    spec = importlib.util.spec_from_file_location(
        "_matchmind_factor_one_runtime", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import Factor One from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, "matchup_advantage_factor", None)
    if not callable(function):
        raise AttributeError(f"matchup_advantage_factor is missing from {path}")
    return function


def predict_cached_match(
    public_match: Mapping[str, Any],
    home_starters: Sequence[Mapping[str, Any]],
    away_starters: Sequence[Mapping[str, Any]],
    history_by_player: Mapping[int, Sequence[Mapping[str, Any]]],
    templates: Mapping[str, Any],
    factor_func: Callable[..., Mapping[str, Any]],
    *,
    radius: float = 5.0,
    mode: str = "sketch",
    aggregate: str = "exposure",
    half_life_days: float = HALF_LIFE_DAYS,
    shrink_minutes: float = SHRINK_MINUTES,
    heatmap_point_count: int = HEATMAP_POINT_COUNT,
    grid_x: int = GRID_X,
    grid_y: int = GRID_Y,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Predict one sanitized target; target scores/statistics are unavailable."""

    match_id = int(public_match["match_id"])
    cutoff = int(public_match["start_timestamp"])
    profile_rows: list[dict[str, Any]] = []
    heatmaps: dict[int, list[tuple[float, float]]] = {}

    for side, starters in (("Home", home_starters), ("Away", away_starters)):
        for starter in starters:
            profile, points = build_player_profile(
                starter,
                match_id,
                cutoff,
                history_by_player,
                templates,
                half_life_days=half_life_days,
                shrink_minutes=shrink_minutes,
                heatmap_point_count=heatmap_point_count,
                grid_x=grid_x,
                grid_y=grid_y,
            )
            profile["side"] = side
            profile["matchweek"] = int(public_match["matchweek"])
            profile_rows.append(profile)
            heatmaps[int(starter["player_id"])] = points

    home_ids = [int(row["player_id"]) for row in home_starters]
    away_ids = [int(row["player_id"]) for row in away_starters]
    profile_by_id = {int(row["player_id"]): row for row in profile_rows}
    home_heatmaps = {
        str(player_id): heatmaps[player_id] for player_id in home_ids
    }
    # SofaScore historical maps are canonical attack-left-to-right.  Put the
    # away team into the common physical matchup frame only at Factor call time.
    away_heatmaps = {
        str(player_id): [
            (PITCH_LENGTH_M - x, PITCH_WIDTH_M - y)
            for x, y in heatmaps[player_id]
        ]
        for player_id in away_ids
    }
    home_ratings = {
        str(player_id): float(profile_by_id[player_id]["rating"])
        for player_id in home_ids
    }
    away_ratings = {
        str(player_id): float(profile_by_id[player_id]["rating"])
        for player_id in away_ids
    }

    factor = factor_func(
        home_heatmaps,
        home_ratings,
        away_heatmaps,
        away_ratings,
        R=radius,
        mode=mode,
        aggregate=aggregate,
    )
    factor_score = float(factor["final_factor_score"])
    baseline_score = 2.0 * (
        statistics.fmean(home_ratings.values())
        - statistics.fmean(away_ratings.values())
    )

    source_ids = sorted(
        {
            int(value)
            for profile in profile_rows
            for value in str(profile["source_match_ids"]).split("|")
            if value
        }
    )
    source_maxima = [
        int(profile["max_source_timestamp"])
        for profile in profile_rows
        if profile["max_source_timestamp"] is not None
    ]
    max_source = max(source_maxima, default=None)
    strict_target_absent = match_id not in source_ids
    strict_sources_before = max_source is None or max_source < cutoff
    same_kickoff_absent = all(
        int(observation["start_timestamp"]) < cutoff
        for values in history_by_player.values()
        for observation in values
    )
    leakage_passed = (
        strict_target_absent and strict_sources_before and same_kickoff_absent
    )
    if not leakage_passed:
        raise AssertionError(f"Prediction-boundary leakage for match {match_id}")

    prediction = {
        **dict(public_match),
        "factor_one_score": factor_score,
        "baseline_score": baseline_score,
        "baseline_rating_gap": baseline_score / 2.0,
        "spatial_delta": factor_score - baseline_score,
        "factor_predicted_sign": sign_outcome(factor_score),
        "baseline_predicted_sign": sign_outcome(baseline_score),
        "factor_predicted_3way": threshold_outcome(
            factor_score, DRAW_THRESHOLD
        ),
        "baseline_predicted_3way": threshold_outcome(
            baseline_score, DRAW_THRESHOLD
        ),
        "draw_threshold": DRAW_THRESHOLD,
        "home_mean_rating": statistics.fmean(home_ratings.values()),
        "away_mean_rating": statistics.fmean(away_ratings.values()),
        "source_match_ids": "|".join(str(value) for value in source_ids),
        "source_match_count": len(source_ids),
        "max_source_timestamp": max_source,
        "max_source_utc": utc_iso(max_source),
        "home_directional_score": float(factor["team_a_directional_score"]),
        "away_directional_score": float(factor["team_b_directional_score"]),
        "directional_symmetry_error": abs(
            float(factor["team_a_directional_score"])
            + float(factor["team_b_directional_score"])
        ),
    }
    audit = {
        "match_id": match_id,
        "matchweek": int(public_match["matchweek"]),
        "start_timestamp": cutoff,
        "kickoff_utc": utc_iso(cutoff),
        "prediction_status": "OK",
        "home_starters": len(home_starters),
        "away_starters": len(away_starters),
        "target_lineup_identity_used": True,
        "target_statistics_used_before_prediction": False,
        "target_heatmap_opened_before_prediction": False,
        "target_match_absent_from_sources": strict_target_absent,
        "same_kickoff_sources_absent": same_kickoff_absent,
        "strict_sources_before_cutoff": strict_sources_before,
        "source_match_count": len(source_ids),
        "max_source_timestamp": max_source,
        "max_source_utc": utc_iso(max_source),
        "leakage_checks_passed": leakage_passed,
        "error": "",
    }
    return prediction, profile_rows, audit


def attach_target_outcome(
    prediction: Mapping[str, Any], target_match: Mapping[str, Any]
) -> dict[str, Any]:
    """Reveal the target label only after the prediction has been produced."""

    row = dict(prediction)
    home_goals = _normal_time_score(target_match, "home")
    away_goals = _normal_time_score(target_match, "away")
    goal_difference = home_goals - away_goals
    actual = outcome_from_goal_difference(goal_difference)
    row.update(
        {
            "home_goals": home_goals,
            "away_goals": away_goals,
            "goal_difference": goal_difference,
            "actual_3way": actual,
            "factor_correct_sign": (
                None
                if actual == "Draw"
                else row["factor_predicted_sign"] == actual
            ),
            "baseline_correct_sign": (
                None
                if actual == "Draw"
                else row["baseline_predicted_sign"] == actual
            ),
            "factor_correct_3way": row["factor_predicted_3way"] == actual,
            "baseline_correct_3way": row["baseline_predicted_3way"] == actual,
        }
    )
    return row


def _average_ranks(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=float)
    start = 0
    while start < len(array):
        finish = start + 1
        while (
            finish < len(array)
            and array[order[finish]] == array[order[start]]
        ):
            finish += 1
        ranks[order[start:finish]] = (start + 1 + finish) / 2.0
        start = finish
    return ranks


def correlation(
    x: Sequence[float], y: Sequence[float], *, rank: bool = False
) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    x_values = _average_ranks(x) if rank else np.asarray(x, dtype=float)
    y_values = _average_ranks(y) if rank else np.asarray(y, dtype=float)
    if float(np.std(x_values)) <= 1e-12 or float(np.std(y_values)) <= 1e-12:
        return None
    return float(np.corrcoef(x_values, y_values)[0, 1])


def evaluate_predictions(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute fixed-threshold and continuous predictive diagnostics."""

    scored = [row for row in rows if row.get("actual_3way") in {"Home", "Draw", "Away"}]
    decisive = [row for row in scored if row["actual_3way"] != "Draw"]
    factor_scores = [float(row["factor_one_score"]) for row in scored]
    baseline_scores = [float(row["baseline_score"]) for row in scored]
    spatial_deltas = [float(row["spatial_delta"]) for row in scored]
    goal_differences = [float(row["goal_difference"]) for row in scored]

    factor_3way = (
        statistics.fmean(bool(row["factor_correct_3way"]) for row in scored)
        if scored
        else None
    )
    baseline_3way = (
        statistics.fmean(bool(row["baseline_correct_3way"]) for row in scored)
        if scored
        else None
    )
    factor_sign = (
        statistics.fmean(bool(row["factor_correct_sign"]) for row in decisive)
        if decisive
        else None
    )
    baseline_sign = (
        statistics.fmean(bool(row["baseline_correct_sign"]) for row in decisive)
        if decisive
        else None
    )
    labels = ("Home", "Draw", "Away")
    confusion = {
        "factor": [
            {
                "actual": actual,
                "predicted": predicted,
                "count": sum(
                    row["actual_3way"] == actual
                    and row["factor_predicted_3way"] == predicted
                    for row in scored
                ),
            }
            for actual in labels
            for predicted in labels
        ],
        "baseline": [
            {
                "actual": actual,
                "predicted": predicted,
                "count": sum(
                    row["actual_3way"] == actual
                    and row["baseline_predicted_3way"] == predicted
                    for row in scored
                ),
            }
            for actual in labels
            for predicted in labels
        ],
    }
    return {
        "matches": len(scored),
        "decisive_matches": len(decisive),
        "draws": len(scored) - len(decisive),
        "factor": {
            "three_way_accuracy": factor_3way,
            "sign_accuracy_decisive": factor_sign,
            "pearson_goal_difference": correlation(
                factor_scores, goal_differences
            ),
            "spearman_goal_difference": correlation(
                factor_scores, goal_differences, rank=True
            ),
        },
        "rating_only_baseline": {
            "three_way_accuracy": baseline_3way,
            "sign_accuracy_decisive": baseline_sign,
            "pearson_goal_difference": correlation(
                baseline_scores, goal_differences
            ),
            "spearman_goal_difference": correlation(
                baseline_scores, goal_differences, rank=True
            ),
        },
        "spatial_increment": {
            "three_way_accuracy_uplift": (
                factor_3way - baseline_3way
                if factor_3way is not None and baseline_3way is not None
                else None
            ),
            "sign_accuracy_uplift": (
                factor_sign - baseline_sign
                if factor_sign is not None and baseline_sign is not None
                else None
            ),
            "pearson_goal_difference": correlation(
                spatial_deltas, goal_differences
            ),
            "spearman_goal_difference": correlation(
                spatial_deltas, goal_differences, rank=True
            ),
        },
        "confusion_matrix": confusion,
    }


def _bootstrap_stat_vector(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    summary = evaluate_predictions(rows)
    factor = summary["factor"]
    baseline = summary["rating_only_baseline"]
    increment = summary["spatial_increment"]
    values = {
        "factor_three_way_accuracy": factor["three_way_accuracy"],
        "baseline_three_way_accuracy": baseline["three_way_accuracy"],
        "three_way_accuracy_uplift": increment["three_way_accuracy_uplift"],
        "factor_sign_accuracy": factor["sign_accuracy_decisive"],
        "baseline_sign_accuracy": baseline["sign_accuracy_decisive"],
        "sign_accuracy_uplift": increment["sign_accuracy_uplift"],
        "factor_pearson_goal_difference": factor["pearson_goal_difference"],
        "baseline_pearson_goal_difference": baseline[
            "pearson_goal_difference"
        ],
        "pearson_uplift": (
            factor["pearson_goal_difference"]
            - baseline["pearson_goal_difference"]
            if factor["pearson_goal_difference"] is not None
            and baseline["pearson_goal_difference"] is not None
            else None
        ),
        "factor_spearman_goal_difference": factor[
            "spearman_goal_difference"
        ],
        "baseline_spearman_goal_difference": baseline[
            "spearman_goal_difference"
        ],
        "spearman_uplift": (
            factor["spearman_goal_difference"]
            - baseline["spearman_goal_difference"]
            if factor["spearman_goal_difference"] is not None
            and baseline["spearman_goal_difference"] is not None
            else None
        ),
    }
    return {
        key: float(value)
        for key, value in values.items()
        if value is not None and math.isfinite(float(value))
    }


def matchweek_block_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    repetitions: int = 10_000,
    seed: int = 20_260_728,
) -> dict[str, Any]:
    """Percentile bootstrap that resamples whole matchweeks as dependence blocks."""

    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    groups: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[int(row["matchweek"])].append(row)
    matchweeks = sorted(groups)
    if not matchweeks:
        return {
            "method": "matchweek cluster bootstrap",
            "blocks": 0,
            "repetitions": repetitions,
            "seed": seed,
            "statistics": {},
        }
    point_estimates = _bootstrap_stat_vector(rows)
    samples: dict[str, list[float]] = {
        key: [] for key in point_estimates
    }
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        selected = rng.choice(matchweeks, size=len(matchweeks), replace=True)
        resampled = [
            row
            for matchweek in selected
            for row in groups[int(matchweek)]
        ]
        replicate = _bootstrap_stat_vector(resampled)
        for key in samples:
            value = replicate.get(key)
            if value is not None and math.isfinite(value):
                samples[key].append(value)

    statistics_rows: dict[str, Any] = {}
    for key, estimate in point_estimates.items():
        values = np.asarray(samples[key], dtype=float)
        item: dict[str, Any] = {
            "estimate": estimate,
            "bootstrap_samples": int(len(values)),
            "ci_95_low": (
                float(np.quantile(values, 0.025)) if len(values) else None
            ),
            "ci_95_high": (
                float(np.quantile(values, 0.975)) if len(values) else None
            ),
            "bootstrap_mean": float(np.mean(values)) if len(values) else None,
        }
        if key.endswith("uplift") and len(values):
            probability_nonpositive = float(np.mean(values <= 0.0))
            probability_nonnegative = float(np.mean(values >= 0.0))
            item["two_sided_zero_p"] = min(
                1.0,
                2.0
                * min(probability_nonpositive, probability_nonnegative),
            )
        statistics_rows[key] = item
    return {
        "method": (
            "Percentile cluster bootstrap; each Premier League matchweek is "
            "resampled as one dependence block"
        ),
        "blocks": len(matchweeks),
        "matchweeks": matchweeks,
        "repetitions": repetitions,
        "seed": seed,
        "statistics": statistics_rows,
    }


def _csv_safe(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (list, tuple, set)):
        return "|".join(str(item) for item in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_safe(row.get(key)) for key in fields})


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _format_pct(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.1%}"


def _format_number(value: Any, digits: int = 3) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def build_report(
    metrics: Mapping[str, Any],
    leakage_rows: Sequence[Mapping[str, Any]],
    player_profiles: Sequence[Mapping[str, Any]],
) -> str:
    summary = metrics["summary"]
    factor = summary["factor"]
    baseline = summary["rating_only_baseline"]
    increment = summary["spatial_increment"]
    bootstrap = metrics["bootstrap"]["statistics"]
    three_way_ci = bootstrap.get("three_way_accuracy_uplift", {})
    sign_ci = bootstrap.get("sign_accuracy_uplift", {})
    pearson_ci = bootstrap.get("pearson_uplift", {})
    spearman_ci = bootstrap.get("spearman_uplift", {})
    passed = sum(bool(row.get("leakage_checks_passed")) for row in leakage_rows)
    rating_imputed = (
        statistics.fmean(bool(row["rating_imputed"]) for row in player_profiles)
        if player_profiles
        else None
    )
    heatmap_imputed = (
        statistics.fmean(bool(row["heatmap_imputed"]) for row in player_profiles)
        if player_profiles
        else None
    )

    three_way_low = three_way_ci.get("ci_95_low")
    three_way_high = three_way_ci.get("ci_95_high")
    pearson_low = pearson_ci.get("ci_95_low")
    spearman_low = spearman_ci.get("ci_95_low")
    enough_blocks = int(metrics["bootstrap"].get("blocks", 0)) >= 10
    if enough_blocks and three_way_low is not None and three_way_low > 0:
        conclusion = (
            "Factor One 在固定三分类规则上相对评分均值基线显示正向增量，"
            "且比赛周区块 bootstrap 的 95% 区间高于 0。"
        )
    elif enough_blocks and three_way_high is not None and three_way_high < 0:
        conclusion = (
            "Factor One 在固定三分类规则上显著弱于评分均值基线；"
            "当前空间权重没有得到支持。"
        )
    elif not enough_blocks:
        conclusion = (
            "当前运行覆盖的比赛周太少，只能用于管线验证，不能据此判断 "
            "Factor One 的预测能力。"
        )
    elif (
        pearson_low is not None
        and pearson_low > 0
        and spearman_low is not None
        and spearman_low > 0
    ):
        conclusion = (
            "Factor One 未能证明胜平负分类准确率有稳定提升，但相对评分均值"
            "基线，它与净胜球的 Pearson 和 Spearman 相关性均有很小的正向"
            "增量。证据支持“轻微改善连续排序”，不足以宣称胜平负预测显著更好。"
        )
    else:
        conclusion = (
            "当前单赛季样本未能证明 Factor One 相对评分均值基线存在稳定增量；"
            "区块 bootstrap 区间包含 0。"
        )

    return f"""# Premier League Factor One 离线回测

## 结论

{conclusion}

## 设计

- 评估范围：英超第 {metrics['configuration']['round_start']}–{metrics['configuration']['round_end']} 轮。
- 第 1–10 轮仅作为同赛季历史预热。
- 预测时点：已公布首发、开球前；目标场 statistics、minutes、rating 和 heatmap 不参与预测。
- 同开球比赛先全部预测，再统一进入历史。
- 评分：历史 SofaScore rating，按分钟和 180 天半衰期加权。
- 热图：每场先归一到 14×10、105×68 米，再聚合为每人固定 120 个等质量点。
- 收缩：450 有效分钟；球队×位置 → 全局位置 → 中性模板。
- 客队热图仅在调用原始 `factor_one.py` 前旋转 180°。
- 三分类平局阈值固定为 ±0.10，没有在测试期调参。

## 结果

| 指标 | Factor One | Rating-only | Factor 增量 |
|---|---:|---:|---:|
| 三分类准确率 | {_format_pct(factor['three_way_accuracy'])} | {_format_pct(baseline['three_way_accuracy'])} | {_format_pct(increment['three_way_accuracy_uplift'])} |
| 非平局方向准确率 | {_format_pct(factor['sign_accuracy_decisive'])} | {_format_pct(baseline['sign_accuracy_decisive'])} | {_format_pct(increment['sign_accuracy_uplift'])} |
| 与净胜球 Pearson | {_format_number(factor['pearson_goal_difference'])} | {_format_number(baseline['pearson_goal_difference'])} | {_format_number(bootstrap.get('pearson_uplift', {}).get('estimate'))} |
| 与净胜球 Spearman | {_format_number(factor['spearman_goal_difference'])} | {_format_number(baseline['spearman_goal_difference'])} | {_format_number(bootstrap.get('spearman_uplift', {}).get('estimate'))} |

- 有效预测：{summary['matches']} 场；非平局：{summary['decisive_matches']} 场；平局：{summary['draws']} 场。
- 三分类增量 95% CI：[{_format_pct(three_way_ci.get('ci_95_low'))}, {_format_pct(three_way_ci.get('ci_95_high'))}]。
- 方向准确率增量 95% CI：[{_format_pct(sign_ci.get('ci_95_low'))}, {_format_pct(sign_ci.get('ci_95_high'))}]。
- Pearson 相关增量 95% CI：[{_format_number(pearson_ci.get('ci_95_low'))}, {_format_number(pearson_ci.get('ci_95_high'))}]。
- Spearman 相关增量 95% CI：[{_format_number(spearman_ci.get('ci_95_low'))}, {_format_number(spearman_ci.get('ci_95_high'))}]。
- bootstrap：按比赛周整块重采样，{metrics['bootstrap']['repetitions']} 次，固定 seed={metrics['bootstrap']['seed']}。

## 防泄漏与覆盖

- 泄漏审计通过：{passed}/{len(leakage_rows)} 场。
- 首发球员评分发生收缩/回退：{_format_pct(rating_imputed)}。
- 首发球员热图发生收缩/回退：{_format_pct(heatmap_imputed)}。
- 每个球员档案均保存 source match IDs、最大来源时间和回退来源。

## 解释限制

1. 当前 `aggregate="exposure"` 的 Factor One 是空间 exposure 加权的评分差；热区的作用是改变球员评分权重，并非独立产生球队强弱信号。
2. Rating-only 使用完全相同的历史评分与首发，仅移除空间权重，因此它是验证 Factor One 空间增量的主要基线。
3. 实际首发仅支持“首发公布后”的 lineup-time 回测，不能解释为提前一天的预测。
4. 单赛季只有 38 个时间区块；小幅准确率变化通常不足以下强结论。
5. 若缓存中历史热图缺失，脚本会使用严格过去的模板回退并在 player_profiles.csv 中标记，而不会读取目标场热图补齐。
6. 当前脚本比较固定分数规则，没有加入主场优势或概率校准；绝对准确率不应当作投注模型表现。
"""


def _missing_prediction_audit(
    public_match: Mapping[str, Any], error: Exception | str
) -> dict[str, Any]:
    return {
        "match_id": int(public_match["match_id"]),
        "matchweek": int(public_match["matchweek"]),
        "start_timestamp": int(public_match["start_timestamp"]),
        "kickoff_utc": public_match["kickoff_utc"],
        "prediction_status": "ERROR",
        "home_starters": None,
        "away_starters": None,
        "target_lineup_identity_used": False,
        "target_statistics_used_before_prediction": False,
        "target_heatmap_opened_before_prediction": False,
        "target_match_absent_from_sources": None,
        "same_kickoff_sources_absent": None,
        "strict_sources_before_cutoff": None,
        "source_match_count": None,
        "max_source_timestamp": None,
        "max_source_utc": "",
        "leakage_checks_passed": False,
        "error": str(error),
    }


def run_cached_backtest(
    *,
    cache_dir: Path,
    factor_func: Callable[..., Mapping[str, Any]],
    round_start: int = 11,
    round_end: int = 38,
    max_evaluation_matches: int | None = None,
    radius: float = 5.0,
    mode: str = "sketch",
    aggregate: str = "exposure",
    half_life_days: float = HALF_LIFE_DAYS,
    shrink_minutes: float = SHRINK_MINUTES,
    heatmap_point_count: int = HEATMAP_POINT_COUNT,
    grid_x: int = GRID_X,
    grid_y: int = GRID_Y,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, int],
    int,
]:
    """Execute the complete offline cache walk-forward."""

    matches_path = cache_dir / "matches.json"
    lineups_dir = cache_dir / "lineups"
    heatmaps_dir = cache_dir / "heatmaps"
    matches = _load_json(matches_path)
    if not isinstance(matches, list):
        raise ValueError(f"{matches_path} must contain a JSON list")

    public_by_id = {
        int(match["id"]): public_match_view(match) for match in matches
    }
    target_matches = [
        match
        for match in sorted(matches, key=lambda row: int(row["startTimestamp"]))
        if round_start
        <= int(match.get("roundInfo", {}).get("round", 0))
        <= round_end
    ]
    if max_evaluation_matches is not None:
        target_matches = target_matches[:max_evaluation_matches]
    selected_target_ids = {int(match["id"]) for match in target_matches}

    history: list[dict[str, Any]] = []
    history_by_player: dict[int, list[dict[str, Any]]] = defaultdict(list)
    predictions: list[dict[str, Any]] = []
    profiles: list[dict[str, Any]] = []
    leakage_audit: list[dict[str, Any]] = []
    heatmap_cache_counts: dict[str, int] = defaultdict(int)

    for batch in group_matches_by_kickoff(matches):
        cutoff = _timestamp_from_mapping(batch[0])
        batch_targets = [
            match for match in batch if int(match["id"]) in selected_target_ids
        ]
        templates = (
            build_template_index(
                history,
                cutoff,
                half_life_days=half_life_days,
                grid_x=grid_x,
                grid_y=grid_y,
            )
            if batch_targets
            else None
        )
        history_size_before_predictions = len(history)

        for target_match in batch_targets:
            public_match = public_by_id[int(target_match["id"])]
            lineup_path = lineups_dir / f"{public_match['match_id']}.json"
            try:
                lineup_response = _load_json(lineup_path)
                # Sanitization is the only target-lineup operation before the
                # prediction.  The returned dictionaries contain no statistics.
                home_starters = sanitize_announced_starters(
                    lineup_response,
                    "home",
                    int(public_match["home_team_id"]),
                    str(public_match["home_team"]),
                )
                away_starters = sanitize_announced_starters(
                    lineup_response,
                    "away",
                    int(public_match["away_team_id"]),
                    str(public_match["away_team"]),
                )
                prediction, match_profiles, audit = predict_cached_match(
                    public_match,
                    home_starters,
                    away_starters,
                    history_by_player,
                    templates or {},
                    factor_func,
                    radius=radius,
                    mode=mode,
                    aggregate=aggregate,
                    half_life_days=half_life_days,
                    shrink_minutes=shrink_minutes,
                    heatmap_point_count=heatmap_point_count,
                    grid_x=grid_x,
                    grid_y=grid_y,
                )
                # Only now is the target result revealed for evaluation.
                predictions.append(
                    attach_target_outcome(prediction, target_match)
                )
                profiles.extend(match_profiles)
                leakage_audit.append(audit)
            except Exception as error:
                leakage_audit.append(
                    _missing_prediction_audit(public_match, error)
                )

        if len(history) != history_size_before_predictions:
            raise AssertionError(
                f"History changed inside kickoff batch {cutoff}"
            )

        # The only place where target-match statistics and heatmap files are
        # allowed to enter state is after every prediction at this kickoff.
        for completed_match in batch:
            public_match = public_by_id[int(completed_match["id"])]
            if public_match["status"] != "finished":
                continue
            lineup_path = lineups_dir / f"{public_match['match_id']}.json"
            if not lineup_path.exists():
                continue
            try:
                lineup_response = _load_json(lineup_path)
                observations, cache_counts = cached_match_observations(
                    public_match,
                    lineup_response,
                    heatmaps_dir,
                    grid_x=grid_x,
                    grid_y=grid_y,
                )
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            for key, count in cache_counts.items():
                heatmap_cache_counts[key] += int(count)
            for observation in observations:
                if int(observation["start_timestamp"]) != cutoff:
                    raise AssertionError("Observation kickoff mismatch")
                history.append(observation)
                history_by_player[int(observation["player_id"])].append(
                    observation
                )

    return (
        predictions,
        profiles,
        leakage_audit,
        dict(heatmap_cache_counts),
        len(target_matches),
    )


def run_pure_function_self_tests() -> None:
    assert sofascore_xy_to_metres(0, 0) == (0.0, 0.0)
    assert sofascore_xy_to_metres(50, 50) == (52.5, 34.0)
    assert sofascore_xy_to_metres(100, 100) == (105.0, 68.0)
    compact = [
        {"x": 0, "y": 0, "count": 1},
        {"x": 100, "y": 100, "count": 3},
    ]
    repeated = [
        {"x": 0, "y": 0},
        {"x": 100, "y": 100},
        {"x": 100, "y": 100},
        {"x": 100, "y": 100},
    ]
    assert sofascore_heatmap_to_equal_mass_points(
        compact, 8
    ) == sofascore_heatmap_to_equal_mass_points(repeated, 8)
    batches = group_matches_by_kickoff(
        [
            {"id": 3, "startTimestamp": 20},
            {"id": 1, "startTimestamp": 10},
            {"id": 2, "startTimestamp": 20},
        ]
    )
    assert [[row["id"] for row in batch] for batch in batches] == [
        [1],
        [2, 3],
    ]
    half_life = recency_weight(0, int(180 * 86400), 180)
    assert math.isclose(half_life, 0.5, rel_tol=0, abs_tol=1e-12)
    density = sofascore_heatmap_to_density(repeated)
    assert density is not None and math.isclose(float(density.sum()), 1.0)

    # Target-statistics canary: arbitrary statistics mutations cannot change
    # the sanitized starter payload.
    base_item = {
        "player": {"id": 1, "name": "Player", "position": "M"},
        "position": "M",
        "substitute": False,
        "statistics": {"rating": 1.0, "minutesPlayed": 1},
    }
    lineup_a = {"home": {"players": [dict(base_item) for _ in range(11)]}}
    lineup_b = json.loads(json.dumps(lineup_a))
    for index, item in enumerate(lineup_a["home"]["players"]):
        item["player"] = {**item["player"], "id": index + 1}
    for index, item in enumerate(lineup_b["home"]["players"]):
        item["player"] = {**item["player"], "id": index + 1}
        item["statistics"] = {"rating": 10.0, "minutesPlayed": 120}
    assert sanitize_announced_starters(
        lineup_a, "home", 9, "Team"
    ) == sanitize_announced_starters(lineup_b, "home", 9, "Team")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Purely offline Premier League Factor One walk-forward backtest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--factor-one", type=Path, default=DEFAULT_FACTOR_ONE)
    parser.add_argument("--round-start", type=int, default=11)
    parser.add_argument("--round-end", type=int, default=38)
    parser.add_argument("--radius", type=float, default=5.0)
    parser.add_argument(
        "--mode", choices=("sketch", "diamond", "lens"), default="sketch"
    )
    parser.add_argument(
        "--aggregate", choices=("exposure", "mean", "sum"), default="exposure"
    )
    parser.add_argument("--half-life-days", type=float, default=HALF_LIFE_DAYS)
    parser.add_argument("--shrink-minutes", type=float, default=SHRINK_MINUTES)
    parser.add_argument(
        "--heatmap-point-count", type=int, default=HEATMAP_POINT_COUNT
    )
    parser.add_argument("--grid-x", type=int, default=GRID_X)
    parser.add_argument("--grid-y", type=int, default=GRID_Y)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_728)
    parser.add_argument(
        "--max-evaluation-matches",
        type=int,
        default=None,
        help="Smoke-test only the first N evaluation matches.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure preprocessing assertions and exit.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.round_start <= 0 or args.round_end < args.round_start:
        raise ValueError("Invalid round range")
    for name in (
        "radius",
        "half_life_days",
        "shrink_minutes",
        "heatmap_point_count",
        "grid_x",
        "grid_y",
        "bootstrap_repetitions",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if (
        args.max_evaluation_matches is not None
        and args.max_evaluation_matches <= 0
    ):
        raise ValueError("--max-evaluation-matches must be positive")


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    if args.self_test:
        run_pure_function_self_tests()
        print("Pure-function self-tests passed.")
        return

    factor_func = load_matchup_advantage_factor(args.factor_one)
    (
        predictions,
        profiles,
        leakage_audit,
        heatmap_cache_counts,
        expected_targets,
    ) = run_cached_backtest(
        cache_dir=args.cache_dir,
        factor_func=factor_func,
        round_start=args.round_start,
        round_end=args.round_end,
        max_evaluation_matches=args.max_evaluation_matches,
        radius=args.radius,
        mode=args.mode,
        aggregate=args.aggregate,
        half_life_days=args.half_life_days,
        shrink_minutes=args.shrink_minutes,
        heatmap_point_count=args.heatmap_point_count,
        grid_x=args.grid_x,
        grid_y=args.grid_y,
    )
    summary = evaluate_predictions(predictions)
    bootstrap = matchweek_block_bootstrap(
        predictions,
        repetitions=args.bootstrap_repetitions,
        seed=args.bootstrap_seed,
    )
    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": (
            "Offline lineup-time, same-kickoff-batched walk-forward backtest"
        ),
        "configuration": {
            "cache_dir": display_path(args.cache_dir),
            "factor_one": display_path(args.factor_one),
            "round_start": args.round_start,
            "round_end": args.round_end,
            "radius_metres": args.radius,
            "mode": args.mode,
            "aggregate": args.aggregate,
            "draw_threshold_fixed": DRAW_THRESHOLD,
            "rating_half_life_days": args.half_life_days,
            "shrinkage_effective_minutes": args.shrink_minutes,
            "pitch_metres": [PITCH_LENGTH_M, PITCH_WIDTH_M],
            "density_grid": [args.grid_x, args.grid_y],
            "equal_mass_points_per_player": args.heatmap_point_count,
            "away_rotation": "x=105-x; y=68-y immediately before Factor One",
            "template_hierarchy": [
                "team_position",
                "global_position",
                "generic_position / neutral rating",
            ],
        },
        "coverage": {
            "evaluation_targets_expected": expected_targets,
            "predictions_scored": len(predictions),
            "prediction_coverage": (
                len(predictions) / expected_targets if expected_targets else None
            ),
            "player_profile_rows": len(profiles),
            "leakage_audits_passed": sum(
                bool(row.get("leakage_checks_passed"))
                for row in leakage_audit
            ),
            "heatmap_cache_status_for_completed_appearances": heatmap_cache_counts,
        },
        "summary": summary,
        "bootstrap": bootstrap,
        "interpretation": (
            "The current exposure aggregate tests whether spatial overlap "
            "weights improve predictions beyond the same starters' unweighted "
            "historical SofaScore ratings."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "predictions.csv", predictions)
    write_csv(args.output_dir / "player_profiles.csv", profiles)
    write_csv(args.output_dir / "leakage_audit.csv", leakage_audit)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(_json_ready(metrics), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "report.md").write_text(
        build_report(metrics, leakage_audit, profiles),
        encoding="utf-8",
    )
    print(
        f"Completed {len(predictions)}/{expected_targets} predictions. "
        f"Outputs: {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
