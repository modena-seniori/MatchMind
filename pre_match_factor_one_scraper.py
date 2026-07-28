"""Leakage-free pre-match backtest for MatchMind Factor One.

The target is the 2022 FIFA World Cup (64 matches).  For every match the
prediction is made from information whose match date/time is strictly earlier
than the target kick-off.  The target match's official starting XI is the only
target-match information used by the model.  Its events are read for scoring
and are appended to the rolling history *after* the prediction.

Historical player profiles come from StatsBomb Open Data:

* Ligue 1 2022/23, restricted to matches before 2022-11-20
* Ligue 1 2021/22
* UEFA Euro 2020
* FIFA World Cup 2018
* La Liga 2020/21

StatsBomb locations are kept in their canonical attack-left-to-right frame
while histories are aggregated.  Only target Team B is rotated 180 degrees
immediately before Factor One, so the two teams occupy a common physical
match-up frame.  This script calls the project's original
``matchup_advantage_factor``; it does not replace or modify Factor One.

The rating is a transparent event-count proxy, not an official StatsBomb
rating.  Results should be described as a historical backtest, not as evidence
of live or betting performance.

Examples
--------
Full tournament::

    python pre_match_factor_one_scraper.py \
      --output-dir results/world_cup_2022_pre_match

Small cache/smoke run::

    python pre_match_factor_one_scraper.py --limit 2 --source-limit 3
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
RAW_ROOT = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SOURCE_REPOSITORY = "https://github.com/statsbomb/open-data"
SOURCE_RELEASE = "https://statsbomb.com/news/statsbomb-release-free-2022-world-cup-data/"
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
STATSBOMB_LENGTH = 120.0
STATSBOMB_WIDTH = 80.0
STATIC_CUTOFF = datetime(2022, 11, 20)
DEFAULT_DRAW_THRESHOLD = 0.10
DEFAULT_MATCHMIND_DIR = Path.home() / "Desktop" / "MatchMind"
DEFAULT_CACHE_DIR = SCRIPT_DIR / "data_cache" / "statsbomb_pre_match"


@dataclass(frozen=True)
class SourceSpec:
    slug: str
    competition_id: int
    season_id: int
    competition_name: str
    season_name: str
    national_teams: bool = False
    target: bool = False


STATIC_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec("ligue1_2022_23_pre_wc", 7, 235, "Ligue 1", "2022/2023"),
    SourceSpec("ligue1_2021_22", 7, 108, "Ligue 1", "2021/2022"),
    SourceSpec("uefa_euro_2020", 55, 43, "UEFA Euro", "2020", national_teams=True),
    SourceSpec("world_cup_2018", 43, 3, "FIFA World Cup", "2018", national_teams=True),
    SourceSpec("la_liga_2020_21", 11, 90, "La Liga", "2020/2021"),
)
TARGET_SOURCE = SourceSpec(
    "world_cup_2022", 43, 106, "FIFA World Cup", "2022", national_teams=True, target=True
)


# Kept explicit in both JSON and CSV output.  Rating = clip(3, 10,
# 6 + sum(feature_count * points_each) * 90 / max(minutes, 30)).
RATING_RULES: dict[str, tuple[float, str]] = {
    "open_play_goals": (1.20, "Non-penalty goals scored"),
    "penalty_goals": (0.80, "Penalty goals scored during match play"),
    "assists": (0.70, "Passes marked as goal assists"),
    "shot_assists": (0.12, "Passes that create a shot but not a goal"),
    "shots_on_target": (0.03, "Non-goal shots saved or sent onto the post"),
    "shots_off_target": (-0.02, "Shots off target"),
    "completed_passes": (0.004, "Completed passes"),
    "incomplete_passes": (-0.010, "Incomplete, out, or offside passes"),
    "successful_dribbles": (0.10, "Completed dribbles"),
    "failed_dribbles": (-0.06, "Incomplete dribbles"),
    "duels_won": (0.07, "Duels with a won/success outcome"),
    "duels_lost": (-0.04, "Duels with a lost outcome"),
    "ball_recoveries": (0.04, "Successful ball recoveries"),
    "failed_recoveries": (-0.04, "Failed ball recoveries"),
    "interceptions": (0.08, "Successful interceptions"),
    "clearances": (0.04, "Clearances"),
    "blocks": (0.06, "Blocks"),
    "fouls_won": (0.04, "Fouls won"),
    "fouls_committed": (-0.06, "Fouls committed"),
    "miscontrols": (-0.05, "Miscontrols"),
    "dispossessed": (-0.05, "Dispossessions"),
    "goalkeeper_saves": (0.12, "Goalkeeper saves"),
    "goalkeeper_claims": (0.06, "Claims, smothers, punches, or sweeper actions"),
    "goals_conceded": (-0.15, "Goals conceded while acting as goalkeeper"),
    "yellow_cards": (-0.25, "Yellow cards"),
    "second_yellow_cards": (-0.60, "Second-yellow dismissals"),
    "red_cards": (-1.00, "Red cards"),
    "own_goals": (-0.80, "Own goals"),
}
FEATURE_NAMES = tuple(RATING_RULES)
POSITION_GROUPS = ("GK", "DEF", "MID", "FWD", "UNKNOWN")


@dataclass(frozen=True)
class FetchConfig:
    cache_dir: Path
    retries: int = 4
    request_delay: float = 0.05
    force: bool = False
    offline: bool = False


@dataclass
class Observation:
    player_id: int
    player_name: str
    team_id: int
    team_name: str
    match_id: int
    match_datetime: datetime
    competition_id: int
    season_id: int
    source_slug: str
    competition_name: str
    season_name: str
    history_type: str
    national_teams: bool
    minutes: float
    starter: bool
    position_name: str
    position_group: str
    density: np.ndarray
    event_points: int
    impact_points: float
    rating: float
    features: dict[str, float]


def _json_from_cache(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _download_json(url: str, destination: Path, config: FetchConfig) -> Any:
    """Read valid cached JSON or atomically download it with exponential retry."""

    if not config.force:
        cached = _json_from_cache(destination)
        if cached is not None:
            return cached
    if config.offline:
        raise FileNotFoundError(f"Offline mode: valid cache file not found: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": "MatchMind-PreMatch-Research/1.0",
        "Accept": "application/json",
    }
    last_error: Exception | None = None
    for attempt in range(config.retries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = response.read()
            data = json.loads(payload.decode("utf-8"))
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(payload)
            temporary.replace(destination)
            if config.request_delay > 0:
                time.sleep(config.request_delay)
            return data
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
        ) as exc:
            last_error = exc
            if attempt + 1 < config.retries:
                time.sleep(min(12.0, 1.0 * (2**attempt)))
    raise RuntimeError(f"Unable to download {url}: {last_error}")


def match_list_url(spec: SourceSpec) -> str:
    return f"{RAW_ROOT}/matches/{spec.competition_id}/{spec.season_id}.json"


def event_url(match_id: int) -> str:
    return f"{RAW_ROOT}/events/{match_id}.json"


def lineup_url(match_id: int) -> str:
    return f"{RAW_ROOT}/lineups/{match_id}.json"


def fetch_match_list(spec: SourceSpec, config: FetchConfig) -> list[dict[str, Any]]:
    """Accept the documented slug layout plus numeric and legacy aliases."""

    source_dir = config.cache_dir / "source_matches"
    preferred = source_dir / f"{spec.slug}.json"
    aliases = [
        source_dir / f"{spec.competition_id}_{spec.season_id}.json",
        config.cache_dir / "matches" / f"{spec.competition_id}_{spec.season_id}.json",
    ]
    legacy_slug_aliases = {
        "ligue1_2022_23_pre_wc": "ligue1_2022_23",
        "uefa_euro_2020": "euro_2020",
    }
    if spec.slug in legacy_slug_aliases:
        aliases.insert(0, source_dir / f"{legacy_slug_aliases[spec.slug]}.json")
    if spec.target:
        aliases.append(config.cache_dir / "matches.json")
    if not config.force:
        for candidate in [preferred, *aliases]:
            cached = _json_from_cache(candidate)
            if isinstance(cached, list):
                return cached
    data = _download_json(match_list_url(spec), preferred, config)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of matches for {spec.slug}")
    return data


def fetch_match_bundle(
    match_id: int, config: FetchConfig
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    events = _download_json(
        event_url(match_id), config.cache_dir / "events" / f"{match_id}.json", config
    )
    lineups = _download_json(
        lineup_url(match_id), config.cache_dir / "lineups" / f"{match_id}.json", config
    )
    if not isinstance(events, list) or not isinstance(lineups, list):
        raise ValueError(f"Unexpected StatsBomb bundle structure for match {match_id}")
    return match_id, events, lineups


def fetch_bundles(
    matches: Sequence[dict[str, Any]], config: FetchConfig, workers: int, label: str
) -> dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    bundles: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    print(f"Caching {len(matches)} {label} match bundles with {workers} workers...")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(fetch_match_bundle, int(match["match_id"]), config): int(match["match_id"])
            for match in matches
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            match_id, events, lineups = future.result()
            bundles[match_id] = (events, lineups)
            if completed == 1 or completed == len(matches) or completed % 10 == 0:
                print(f"  cached {completed}/{len(matches)} {label}")
    return bundles


def parse_match_datetime(match: dict[str, Any]) -> datetime:
    date_text = str(match["match_date"])
    kick_off = str(match.get("kick_off") or "00:00:00")
    kick_off = kick_off.rstrip("Z")
    try:
        return datetime.fromisoformat(f"{date_text}T{kick_off}")
    except ValueError:
        return datetime.fromisoformat(date_text)


def parse_clock(value: str | None) -> float | None:
    if not value:
        return None
    parts = value.split(":")
    if len(parts) < 2:
        return float(parts[0])
    return float(parts[0]) + float(parts[1]) / 60.0


def match_end_minute(events: Sequence[dict[str, Any]]) -> float:
    playable = [
        float(event.get("minute", 0)) + float(event.get("second", 0)) / 60.0
        for event in events
        if 1 <= int(event.get("period", 0)) <= 4
    ]
    return max(playable, default=90.0)


def position_group(position_name: str) -> str:
    name = position_name.lower()
    if "goalkeeper" in name:
        return "GK"
    if "back" in name or "sweeper" in name:
        return "DEF"
    if "midfield" in name:
        return "MID"
    if any(word in name for word in ("forward", "striker", "wing")):
        return "FWD"
    return "UNKNOWN"


def _union_interval_minutes(intervals: Sequence[tuple[float, float]]) -> float:
    """Return interval-union length; StatsBomb tactical shifts may overlap."""

    ordered = sorted((start, finish) for start, finish in intervals if finish > start)
    if not ordered:
        return 0.0
    total = 0.0
    current_start, current_finish = ordered[0]
    for start, finish in ordered[1:]:
        if start <= current_finish + 1e-9:
            current_finish = max(current_finish, finish)
        else:
            total += current_finish - current_start
            current_start, current_finish = start, finish
    return total + current_finish - current_start


def build_appearance_index(
    lineups: Sequence[dict[str, Any]], end_minute: float
) -> dict[int, dict[str, Any]]:
    """Build prior-match minutes/positions; target XI parsing is separate."""

    result: dict[int, dict[str, Any]] = {}
    for team in lineups:
        team_id = int(team["team_id"])
        team_name = str(team["team_name"])
        for player in team.get("lineup", []):
            intervals: list[tuple[float, float, str]] = []
            starter = False
            for item in player.get("positions", []):
                start = parse_clock(item.get("from")) or 0.0
                finish = parse_clock(item.get("to"))
                finish = end_minute if finish is None else finish
                finish = max(start, min(float(finish), end_minute))
                intervals.append((start, finish, str(item.get("position") or "")))
                starter = starter or item.get("start_reason") == "Starting XI"
            # Multiple position rows may overlap after a tactical shift.  A
            # simple sum double-counts the player; union the time intervals.
            minutes = _union_interval_minutes([(start, finish) for start, finish, _ in intervals])
            primary = ""
            if intervals:
                by_position: dict[str, list[tuple[float, float]]] = defaultdict(list)
                for start, finish, position in intervals:
                    by_position[position].append((start, finish))
                primary = max(
                    by_position,
                    key=lambda position: _union_interval_minutes(by_position[position]),
                )
            result[int(player["player_id"])] = {
                "player_id": int(player["player_id"]),
                "player_name": str(player["player_name"]),
                "team_id": team_id,
                "team_name": team_name,
                "minutes": max(0.0, minutes),
                "starter": starter,
                "position_name": primary,
            }
    return result


def extract_official_starting_xi(
    lineups: Sequence[dict[str, Any]], team_id: int
) -> list[dict[str, Any]]:
    """Read only initial XI fields; never read target ``to``/minutes/subs."""

    team = next((item for item in lineups if int(item["team_id"]) == team_id), None)
    if team is None:
        raise ValueError(f"No lineup for team {team_id}")
    starters: list[dict[str, Any]] = []
    for player in team.get("lineup", []):
        initial = next(
            (
                item
                for item in player.get("positions", [])
                if item.get("start_reason") == "Starting XI"
                and abs((parse_clock(item.get("from")) or 0.0)) <= 1e-9
            ),
            None,
        )
        if initial is None:
            continue
        position_name = str(initial.get("position") or "")
        starters.append(
            {
                "player_id": int(player["player_id"]),
                "player_name": str(player["player_name"]),
                "team_id": int(team["team_id"]),
                "team_name": str(team["team_name"]),
                "position_name": position_name,
                "position_group": position_group(position_name),
            }
        )
    if len(starters) != 11:
        raise AssertionError(f"Expected exactly 11 official starters for team {team_id}; got {len(starters)}")
    if len({starter["player_id"] for starter in starters}) != 11:
        raise AssertionError(f"Duplicate player in starting XI for team {team_id}")
    return starters


def _is_success(name: str) -> bool:
    value = name.lower()
    return "won" in value or "success" in value or "complete" in value


def collect_event_inputs(
    events: Sequence[dict[str, Any]],
) -> tuple[dict[int, dict[str, float]], dict[int, list[tuple[float, float]]]]:
    stats: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    locations: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for event in events:
        if int(event.get("period", 0)) > 4:
            continue
        player = event.get("player")
        team = event.get("team")
        if not player or not team:
            continue
        player_id = int(player["id"])
        location = event.get("location")
        if isinstance(location, list) and len(location) >= 2:
            # StatsBomb event coordinates are canonical attack-oriented here.
            raw_x = min(STATSBOMB_LENGTH, max(0.0, float(location[0])))
            raw_y = min(STATSBOMB_WIDTH, max(0.0, float(location[1])))
            locations[player_id].append(
                (
                    raw_x / STATSBOMB_LENGTH * PITCH_LENGTH_M,
                    raw_y / STATSBOMB_WIDTH * PITCH_WIDTH_M,
                )
            )

        event_type = event.get("type", {}).get("name", "")
        if event_type == "Shot":
            detail = event.get("shot", {})
            outcome = detail.get("outcome", {}).get("name", "")
            shot_type = detail.get("type", {}).get("name", "")
            if outcome == "Goal":
                key = "penalty_goals" if shot_type == "Penalty" else "open_play_goals"
                stats[player_id][key] += 1
            elif outcome in {"Saved", "Saved to Post", "Post"}:
                stats[player_id]["shots_on_target"] += 1
            elif outcome in {"Off T", "Wayward"}:
                stats[player_id]["shots_off_target"] += 1
        elif event_type == "Pass":
            detail = event.get("pass", {})
            outcome = detail.get("outcome", {}).get("name")
            stats[player_id]["completed_passes" if outcome is None else "incomplete_passes"] += 1
            if detail.get("goal_assist"):
                stats[player_id]["assists"] += 1
            elif detail.get("shot_assist"):
                stats[player_id]["shot_assists"] += 1
        elif event_type == "Dribble":
            outcome = event.get("dribble", {}).get("outcome", {}).get("name", "")
            stats[player_id]["successful_dribbles" if _is_success(outcome) else "failed_dribbles"] += 1
        elif event_type == "Duel":
            outcome = event.get("duel", {}).get("outcome", {}).get("name", "")
            stats[player_id]["duels_won" if _is_success(outcome) else "duels_lost"] += 1
        elif event_type == "Ball Recovery":
            failure = bool(event.get("ball_recovery", {}).get("recovery_failure"))
            stats[player_id]["failed_recoveries" if failure else "ball_recoveries"] += 1
        elif event_type == "Interception":
            outcome = event.get("interception", {}).get("outcome", {}).get("name", "")
            if not outcome or _is_success(outcome):
                stats[player_id]["interceptions"] += 1
        elif event_type == "Clearance":
            stats[player_id]["clearances"] += 1
        elif event_type == "Block":
            stats[player_id]["blocks"] += 1
        elif event_type == "Foul Won":
            stats[player_id]["fouls_won"] += 1
        elif event_type == "Foul Committed":
            stats[player_id]["fouls_committed"] += 1
        elif event_type == "Miscontrol":
            stats[player_id]["miscontrols"] += 1
        elif event_type == "Dispossessed":
            stats[player_id]["dispossessed"] += 1
        elif event_type == "Goal Keeper":
            detail = event.get("goalkeeper", {})
            action = detail.get("type", {}).get("name", "").lower()
            outcome = detail.get("outcome", {}).get("name", "").lower()
            if "saved" in action or "saved" in outcome:
                stats[player_id]["goalkeeper_saves"] += 1
            if any(word in action for word in ("claim", "smother", "punch", "sweeper")):
                stats[player_id]["goalkeeper_claims"] += 1
            if "goal conceded" in action or "goal conceded" in outcome:
                stats[player_id]["goals_conceded"] += 1
        elif event_type == "Own Goal Against":
            stats[player_id]["own_goals"] += 1

        card = None
        if event_type == "Foul Committed":
            card = event.get("foul_committed", {}).get("card", {}).get("name")
        elif event_type == "Bad Behaviour":
            card = event.get("bad_behaviour", {}).get("card", {}).get("name")
        if card == "Yellow Card":
            stats[player_id]["yellow_cards"] += 1
        elif card == "Second Yellow":
            stats[player_id]["second_yellow_cards"] += 1
        elif card == "Red Card":
            stats[player_id]["red_cards"] += 1
    return stats, locations


def density_from_points(
    points: Sequence[tuple[float, float]], grid_x: int, grid_y: int
) -> np.ndarray:
    density = np.zeros((grid_x, grid_y), dtype=float)
    for x_m, y_m in points:
        x_bin = min(grid_x - 1, max(0, int(x_m / PITCH_LENGTH_M * grid_x)))
        y_bin = min(grid_y - 1, max(0, int(y_m / PITCH_WIDTH_M * grid_y)))
        density[x_bin, y_bin] += 1.0
    total = float(density.sum())
    if total > 0:
        density /= total
    return density


def build_match_observations(
    match: dict[str, Any],
    events: Sequence[dict[str, Any]],
    lineups: Sequence[dict[str, Any]],
    spec: SourceSpec,
    history_type: str,
    grid_x: int,
    grid_y: int,
) -> list[Observation]:
    match_id = int(match["match_id"])
    match_datetime = parse_match_datetime(match)
    appearances = build_appearance_index(lineups, match_end_minute(events))
    stats, locations = collect_event_inputs(events)
    observations: list[Observation] = []
    for player_id, appearance in appearances.items():
        minutes = float(appearance["minutes"])
        if minutes <= 0:
            continue
        features = {name: float(stats[player_id].get(name, 0.0)) for name in FEATURE_NAMES}
        impact = sum(features[name] * RATING_RULES[name][0] for name in FEATURE_NAMES)
        per_90_impact = impact * 90.0 / max(30.0, minutes)
        rating = min(10.0, max(3.0, 6.0 + per_90_impact))
        point_list = locations.get(player_id, [])
        position_name = str(appearance["position_name"])
        observations.append(
            Observation(
                player_id=player_id,
                player_name=str(appearance["player_name"]),
                team_id=int(appearance["team_id"]),
                team_name=str(appearance["team_name"]),
                match_id=match_id,
                match_datetime=match_datetime,
                competition_id=spec.competition_id,
                season_id=spec.season_id,
                source_slug=spec.slug,
                competition_name=spec.competition_name,
                season_name=spec.season_name,
                history_type=history_type,
                national_teams=spec.national_teams,
                minutes=minutes,
                starter=bool(appearance["starter"]),
                position_name=position_name,
                position_group=position_group(position_name),
                density=density_from_points(point_list, grid_x, grid_y),
                event_points=len(point_list),
                impact_points=float(impact),
                rating=float(rating),
                features=features,
            )
        )
    return observations


@dataclass
class TemplateProfile:
    density: np.ndarray
    rating: float
    source_label: str
    raw_minutes: float
    effective_minutes: float
    observation_count: int
    source_match_ids: tuple[int, ...]
    max_source_datetime: datetime | None


def recency_factor(source_datetime: datetime, cutoff: datetime, half_life_days: float) -> float:
    age_days = max(0.0, (cutoff - source_datetime).total_seconds() / 86400.0)
    return math.exp(-math.log(2.0) * age_days / half_life_days)


def eligible_observations(
    observations: Iterable[Observation], cutoff: datetime, lookback_days: float
) -> list[Observation]:
    eligible: list[Observation] = []
    for observation in observations:
        if not observation.match_datetime < cutoff:
            continue
        age_days = (cutoff - observation.match_datetime).total_seconds() / 86400.0
        if age_days <= lookback_days:
            eligible.append(observation)
    return eligible


def generic_position_density(position: str, grid_x: int, grid_y: int) -> np.ndarray:
    centers = {
        "GK": (7.5, 34.0, 8.0, 15.0),
        "DEF": (29.0, 34.0, 14.0, 23.0),
        "MID": (53.0, 34.0, 18.0, 25.0),
        "FWD": (82.0, 34.0, 15.0, 23.0),
        "UNKNOWN": (52.5, 34.0, 24.0, 27.0),
    }
    center_x, center_y, sigma_x, sigma_y = centers.get(position, centers["UNKNOWN"])
    x = (np.arange(grid_x, dtype=float) + 0.5) * PITCH_LENGTH_M / grid_x
    y = (np.arange(grid_y, dtype=float) + 0.5) * PITCH_WIDTH_M / grid_y
    xx, yy = np.meshgrid(x, y, indexing="ij")
    density = np.exp(
        -0.5 * (((xx - center_x) / sigma_x) ** 2 + ((yy - center_y) / sigma_y) ** 2)
    )
    return density / density.sum()


def _template_from_observations(
    observations: Sequence[Observation],
    cutoff: datetime,
    half_life_days: float,
    source_label: str,
    grid_x: int,
    grid_y: int,
    fallback_position: str,
) -> TemplateProfile:
    density_sum = np.zeros((grid_x, grid_y), dtype=float)
    density_weight = 0.0
    rating_sum = 0.0
    rating_weight = 0.0
    raw_minutes = 0.0
    effective_minutes = 0.0
    match_ids: set[int] = set()
    max_source: datetime | None = None
    for observation in observations:
        assert observation.match_datetime < cutoff
        recency = recency_factor(observation.match_datetime, cutoff, half_life_days)
        weight = recency * observation.minutes / 90.0
        raw_minutes += observation.minutes
        effective_minutes += observation.minutes * recency
        rating_sum += weight * observation.rating
        rating_weight += weight
        if observation.density.sum() > 0:
            density_sum += weight * observation.density
            density_weight += weight
        match_ids.add(observation.match_id)
        if max_source is None or observation.match_datetime > max_source:
            max_source = observation.match_datetime
    if density_weight > 0:
        density = density_sum / density_weight
        density /= density.sum()
    else:
        density = generic_position_density(fallback_position, grid_x, grid_y)
    rating = rating_sum / rating_weight if rating_weight > 0 else 6.0
    return TemplateProfile(
        density=density,
        rating=float(rating),
        source_label=source_label,
        raw_minutes=float(raw_minutes),
        effective_minutes=float(effective_minutes),
        observation_count=len(observations),
        source_match_ids=tuple(sorted(match_ids)),
        max_source_datetime=max_source,
    )


def build_templates(
    all_history: Sequence[Observation],
    cutoff: datetime,
    half_life_days: float,
    lookback_days: float,
    grid_x: int,
    grid_y: int,
) -> tuple[dict[tuple[int, str], TemplateProfile], dict[str, TemplateProfile]]:
    """Build leakage-safe team+position and global position priors.

    Team priors intentionally use only the pre-World-Cup national-team
    sources (Euro 2020 and World Cup 2018).  Global position priors may also
    use club and already-completed rolling World Cup history.
    """

    eligible = eligible_observations(all_history, cutoff, lookback_days)
    team_position_groups: dict[tuple[int, str], list[Observation]] = defaultdict(list)
    global_groups: dict[str, list[Observation]] = defaultdict(list)
    for observation in eligible:
        global_groups[observation.position_group].append(observation)
        if observation.national_teams and observation.history_type == "static_pre_wc":
            team_position_groups[(observation.team_id, observation.position_group)].append(observation)

    team_templates = {
        key: _template_from_observations(
            values,
            cutoff,
            half_life_days,
            "team_position_pre_wc_national",
            grid_x,
            grid_y,
            key[1],
        )
        for key, values in team_position_groups.items()
        if values
    }
    global_templates = {
        group: _template_from_observations(
            global_groups.get(group, []),
            cutoff,
            half_life_days,
            "global_position",
            grid_x,
            grid_y,
            group,
        )
        for group in POSITION_GROUPS
        if global_groups.get(group)
    }
    return team_templates, global_templates


def choose_fallback_template(
    team_id: int,
    group: str,
    team_templates: dict[tuple[int, str], TemplateProfile],
    global_templates: dict[str, TemplateProfile],
    grid_x: int,
    grid_y: int,
) -> TemplateProfile:
    if (team_id, group) in team_templates:
        return team_templates[(team_id, group)]
    if group in global_templates:
        return global_templates[group]
    if "UNKNOWN" in global_templates:
        return global_templates["UNKNOWN"]
    return TemplateProfile(
        density=generic_position_density(group, grid_x, grid_y),
        rating=6.0,
        source_label="generic_position_neutral",
        raw_minutes=0.0,
        effective_minutes=0.0,
        observation_count=0,
        source_match_ids=(),
        max_source_datetime=None,
    )


def density_to_equal_mass_points(
    density: np.ndarray, point_count: int
) -> list[tuple[float, float]]:
    """Deterministic systematic quantiles; every returned point has equal mass."""

    probabilities = np.asarray(density, dtype=float).reshape(-1)
    total = float(probabilities.sum())
    if total <= 0:
        raise ValueError("Cannot sample an empty heatmap density")
    probabilities /= total
    cdf = np.cumsum(probabilities)
    quantiles = (np.arange(point_count, dtype=float) + 0.5) / point_count
    flat_indices = np.searchsorted(cdf, quantiles, side="left")
    grid_x, grid_y = density.shape
    points: list[tuple[float, float]] = []
    for flat_index in flat_indices:
        x_bin = int(flat_index) // grid_y
        y_bin = int(flat_index) % grid_y
        points.append(
            (
                (x_bin + 0.5) * PITCH_LENGTH_M / grid_x,
                (y_bin + 0.5) * PITCH_WIDTH_M / grid_y,
            )
        )
    return points


def _iso_or_blank(value: datetime | None) -> str:
    return value.isoformat() if value is not None else ""


def build_player_profile(
    starter: dict[str, Any],
    target_match_id: int,
    cutoff: datetime,
    history_by_player: dict[int, list[Observation]],
    team_templates: dict[tuple[int, str], TemplateProfile],
    global_templates: dict[str, TemplateProfile],
    half_life_days: float,
    lookback_days: float,
    shrink_minutes: float,
    heatmap_points: int,
    grid_x: int,
    grid_y: int,
) -> tuple[dict[str, Any], list[tuple[float, float]], list[dict[str, Any]], list[Observation]]:
    player_id = int(starter["player_id"])
    direct = eligible_observations(history_by_player.get(player_id, []), cutoff, lookback_days)
    assert all(observation.match_id != target_match_id for observation in direct)
    assert all(observation.match_datetime < cutoff for observation in direct)

    # The official initial target position is safe pre-match information.  If
    # StatsBomb labels it UNKNOWN, prior position minutes supply a stable group.
    target_group = str(starter["position_group"])
    if target_group == "UNKNOWN" and direct:
        group_weights: dict[str, float] = defaultdict(float)
        for observation in direct:
            recency = recency_factor(observation.match_datetime, cutoff, half_life_days)
            group_weights[observation.position_group] += observation.minutes * recency
        if group_weights:
            target_group = max(group_weights, key=group_weights.get)

    fallback = choose_fallback_template(
        int(starter["team_id"]), target_group, team_templates, global_templates, grid_x, grid_y
    )
    density_sum = np.zeros((grid_x, grid_y), dtype=float)
    density_weight = 0.0
    rating_sum = 0.0
    rating_weight = 0.0
    raw_minutes = 0.0
    effective_minutes = 0.0
    density_raw_minutes = 0.0
    density_effective_minutes = 0.0
    history_types: dict[str, int] = defaultdict(int)
    source_rows: list[dict[str, Any]] = []
    for observation in direct:
        recency = recency_factor(observation.match_datetime, cutoff, half_life_days)
        minute_weight = observation.minutes / 90.0
        combined_weight = recency * minute_weight
        raw_minutes += observation.minutes
        effective_minutes += observation.minutes * recency
        rating_sum += observation.rating * combined_weight
        rating_weight += combined_weight
        if observation.density.sum() > 0:
            density_sum += observation.density * combined_weight
            density_weight += combined_weight
            density_raw_minutes += observation.minutes
            density_effective_minutes += observation.minutes * recency
        history_types[observation.history_type] += 1
        source_rows.append(
            {
                "target_match_id": target_match_id,
                "cutoff_datetime": cutoff.isoformat(),
                "player_id": player_id,
                "player_name": starter["player_name"],
                "target_team_id": starter["team_id"],
                "target_team": starter["team_name"],
                "source_match_id": observation.match_id,
                "source_datetime": observation.match_datetime.isoformat(),
                "source_slug": observation.source_slug,
                "competition": observation.competition_name,
                "season": observation.season_name,
                "history_type": observation.history_type,
                "source_team_id": observation.team_id,
                "source_team": observation.team_name,
                "source_position": observation.position_name,
                "source_position_group": observation.position_group,
                "minutes": round(observation.minutes, 4),
                "event_points": observation.event_points,
                "source_rating": round(observation.rating, 8),
                "recency_weight": round(recency, 10),
                "minute_weight": round(minute_weight, 10),
                "combined_weight": round(combined_weight, 10),
                "strict_current_match_absent": observation.match_id != target_match_id,
                "strict_source_before_cutoff": observation.match_datetime < cutoff,
            }
        )

    direct_density = density_sum / density_weight if density_weight > 0 else fallback.density
    direct_rating = rating_sum / rating_weight if rating_weight > 0 else fallback.rating
    # Recency-weighted effective minutes drive shrinkage; old tournaments do
    # not count as fully recent even if the player logged many raw minutes.
    base_alpha = min(1.0, max(0.0, effective_minutes / shrink_minutes))
    density_alpha = base_alpha if density_weight > 0 else 0.0
    rating_alpha = base_alpha if rating_weight > 0 else 0.0
    final_density = density_alpha * direct_density + (1.0 - density_alpha) * fallback.density
    final_density /= final_density.sum()
    final_rating = rating_alpha * direct_rating + (1.0 - rating_alpha) * fallback.rating
    final_rating = min(10.0, max(3.0, float(final_rating)))

    if density_alpha >= 1.0 - 1e-12:
        profile_source = "player_history"
    elif density_alpha > 0:
        profile_source = f"mixed_player+{fallback.source_label}"
    else:
        profile_source = fallback.source_label
    if rating_alpha >= 1.0 - 1e-12:
        rating_source = "player_history"
    elif rating_alpha > 0:
        rating_source = f"mixed_player+{fallback.source_label}"
    elif fallback.observation_count:
        rating_source = fallback.source_label
    else:
        rating_source = "neutral_6"

    direct_ids = sorted({observation.match_id for observation in direct})
    max_direct = max((observation.match_datetime for observation in direct), default=None)
    used_template_ids = fallback.source_match_ids if min(density_alpha, rating_alpha) < 1.0 else ()
    used_max = [date for date in (max_direct, fallback.max_source_datetime if used_template_ids else None) if date]
    max_used = max(used_max, default=None)
    assert max_used is None or max_used < cutoff
    strict_no_current = target_match_id not in set(direct_ids) | set(used_template_ids)
    assert strict_no_current

    row = {
        "match_id": target_match_id,
        "cutoff_datetime": cutoff.isoformat(),
        "team_id": int(starter["team_id"]),
        "team": starter["team_name"],
        "player_id": player_id,
        "player_name": starter["player_name"],
        "initial_position": starter["position_name"],
        "position_group": target_group,
        "profile_source": profile_source,
        "rating_source": rating_source,
        "fallback_source": fallback.source_label,
        "history_match_count": len(direct_ids),
        "history_observation_count": len(direct),
        "history_minutes": round(raw_minutes, 4),
        "effective_history_minutes": round(effective_minutes, 4),
        "density_history_minutes": round(density_raw_minutes, 4),
        "effective_density_minutes": round(density_effective_minutes, 4),
        "shrinkage_alpha": round(base_alpha, 8),
        "density_alpha": round(density_alpha, 8),
        "rating_alpha": round(rating_alpha, 8),
        "profile_confidence": round(base_alpha, 8),
        "direct_history": bool(direct),
        "informative_history": base_alpha >= 0.20,
        "high_confidence_history": base_alpha >= 0.75,
        "fully_imputed": not direct,
        "heatmap_imputed": density_alpha < 1.0 - 1e-12,
        "rating_imputed": rating_alpha < 1.0 - 1e-12,
        "static_history_matches": history_types.get("static_pre_wc", 0),
        "rolling_world_cup_matches": history_types.get("rolling_world_cup", 0),
        "source_match_ids": "|".join(str(match_id) for match_id in direct_ids),
        "source_match_count": len(direct_ids),
        "max_source_date": _iso_or_blank(max_direct),
        "template_source_match_ids": "|".join(str(match_id) for match_id in used_template_ids),
        "template_source_match_count": len(used_template_ids),
        "template_max_source_date": _iso_or_blank(
            fallback.max_source_datetime if used_template_ids else None
        ),
        "max_input_source_date": _iso_or_blank(max_used),
        "rating": round(final_rating, 8),
        "heatmap_points": heatmap_points,
        "strict_current_match_absent": strict_no_current,
        "strict_dates_before_cutoff": max_used is None or max_used < cutoff,
    }
    return row, density_to_equal_mass_points(final_density, heatmap_points), source_rows, direct


def load_matchup_advantage_factor(matchmind_dir: Path) -> Callable[..., dict[str, Any]]:
    path = matchmind_dir / "factor_one.py"
    if not path.exists():
        raise FileNotFoundError(f"MatchMind Factor One module not found: {path}")
    spec = importlib.util.spec_from_file_location("matchmind_factor_one", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, "matchup_advantage_factor", None)
    if not callable(function):
        raise AttributeError(f"matchup_advantage_factor not found in {path}")
    return function


def count_goals(
    events: Sequence[dict[str, Any]], home_team_id: int, away_team_id: int, periods: Iterable[int]
) -> tuple[int, int]:
    allowed = set(periods)
    goals = {home_team_id: 0, away_team_id: 0}
    for event in events:
        if int(event.get("period", 0)) not in allowed:
            continue
        team_id = int(event.get("team", {}).get("id", -1))
        event_type = event.get("type", {}).get("name")
        if event_type == "Shot" and event.get("shot", {}).get("outcome", {}).get("name") == "Goal":
            if team_id in goals:
                goals[team_id] += 1
        elif event_type == "Own Goal For" and team_id in goals:
            goals[team_id] += 1
    return goals[home_team_id], goals[away_team_id]


def outcome_from_difference(difference: float) -> str:
    if difference > 0:
        return "Team A"
    if difference < 0:
        return "Team B"
    return "Draw"


def threshold_outcome(score: float, threshold: float) -> str:
    if score > threshold:
        return "Team A"
    if score < -threshold:
        return "Team B"
    return "Draw"


def _average_rank(values: Sequence[float]) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    order = np.argsort(values_array, kind="mergesort")
    ranks = np.empty(len(values_array), dtype=float)
    start = 0
    while start < len(values_array):
        finish = start + 1
        while finish < len(values_array) and values_array[order[finish]] == values_array[order[start]]:
            finish += 1
        ranks[order[start:finish]] = (start + 1 + finish) / 2.0
        start = finish
    return ranks


def correlation(x: Sequence[float], y: Sequence[float], rank: bool = False) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    x_values = _average_rank(x) if rank else np.asarray(x, dtype=float)
    y_values = _average_rank(y) if rank else np.asarray(y, dtype=float)
    if np.std(x_values) <= 1e-12 or np.std(y_values) <= 1e-12:
        return None
    return float(np.corrcoef(x_values, y_values)[0, 1])


def analyse_target_match(
    match: dict[str, Any],
    events: Sequence[dict[str, Any]],
    lineups: Sequence[dict[str, Any]],
    history_by_player: dict[int, list[Observation]],
    all_history: Sequence[Observation],
    matchup_factor: Callable[..., dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    match_id = int(match["match_id"])
    cutoff = parse_match_datetime(match)
    home_team_id = int(match["home_team"]["home_team_id"])
    away_team_id = int(match["away_team"]["away_team_id"])
    home_team = str(match["home_team"]["home_team_name"])
    away_team = str(match["away_team"]["away_team_name"])
    stage = str(match.get("competition_stage", {}).get("name", ""))

    team_templates, global_templates = build_templates(
        all_history,
        cutoff,
        args.half_life_days,
        args.lookback_days,
        args.grid_x,
        args.grid_y,
    )
    home_starters = extract_official_starting_xi(lineups, home_team_id)
    away_starters = extract_official_starting_xi(lineups, away_team_id)
    profile_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    heatmaps: dict[int, list[tuple[float, float]]] = {}
    for side, starters in (("Team A", home_starters), ("Team B", away_starters)):
        for starter in starters:
            profile, points, player_sources, _ = build_player_profile(
                starter,
                match_id,
                cutoff,
                history_by_player,
                team_templates,
                global_templates,
                args.half_life_days,
                args.lookback_days,
                args.shrink_minutes,
                args.heatmap_points,
                args.grid_x,
                args.grid_y,
            )
            profile.update(
                {
                    "match_datetime": cutoff.isoformat(),
                    "match_date": str(match["match_date"]),
                    "stage": stage,
                    "team_side": side,
                }
            )
            profile_rows.append(profile)
            source_rows.extend(player_sources)
            # All stored profiles are canonical attack-left-to-right.  Rotate
            # only target Team B immediately before the Factor One call.
            if side == "Team B":
                points = [(PITCH_LENGTH_M - x, PITCH_WIDTH_M - y) for x, y in points]
            heatmaps[int(starter["player_id"])] = points

    assert len(profile_rows) == 22
    assert all(row["strict_current_match_absent"] for row in profile_rows)
    assert all(row["strict_dates_before_cutoff"] for row in profile_rows)
    home_ids = [int(starter["player_id"]) for starter in home_starters]
    away_ids = [int(starter["player_id"]) for starter in away_starters]
    profile_by_id = {int(row["player_id"]): row for row in profile_rows}
    home_heatmaps = {str(player_id): heatmaps[player_id] for player_id in home_ids}
    away_heatmaps = {str(player_id): heatmaps[player_id] for player_id in away_ids}
    home_ratings = {str(player_id): float(profile_by_id[player_id]["rating"]) for player_id in home_ids}
    away_ratings = {str(player_id): float(profile_by_id[player_id]["rating"]) for player_id in away_ids}

    # Prediction boundary: no target-match performance fields have been read
    # before this call.  The current match is absent from all direct/template
    # provenance and all source timestamps are strictly before kick-off.
    factor = matchup_factor(
        home_heatmaps,
        home_ratings,
        away_heatmaps,
        away_ratings,
        R=args.radius,
        mode=args.mode,
        aggregate=args.aggregate,
    )
    factor_score = float(factor["final_factor_score"])
    baseline_gap = float(np.mean(list(home_ratings.values())) - np.mean(list(away_ratings.values())))
    baseline_score = 2.0 * baseline_gap
    predicted = threshold_outcome(factor_score, args.draw_threshold)
    baseline_predicted = threshold_outcome(baseline_score, args.draw_threshold)

    # Scoring happens only after the pre-match prediction above.
    home_goals, away_goals = count_goals(events, home_team_id, away_team_id, [1, 2])
    goal_difference = home_goals - away_goals
    actual = outcome_from_difference(goal_difference)

    direct_coverage = sum(bool(row["direct_history"]) for row in profile_rows) / 22.0
    informative_coverage = sum(bool(row["informative_history"]) for row in profile_rows) / 22.0
    high_coverage = sum(bool(row["high_confidence_history"]) for row in profile_rows) / 22.0
    mean_confidence = float(np.mean([float(row["profile_confidence"]) for row in profile_rows]))
    if mean_confidence >= 0.75 and direct_coverage >= 0.80:
        profile_mix_class = "player-history"
    elif mean_confidence < 0.35 or direct_coverage < 0.50:
        profile_mix_class = "template-heavy"
    else:
        profile_mix_class = "mixed"
    separation_confidence = 1.0 - math.exp(-abs(factor_score) / 0.50)
    prediction_confidence = mean_confidence * separation_confidence

    all_source_ids: set[int] = set()
    input_source_dates: list[datetime] = []
    for row in profile_rows:
        for field in ("source_match_ids", "template_source_match_ids"):
            all_source_ids.update(int(value) for value in str(row[field]).split("|") if value)
        if row["max_input_source_date"]:
            input_source_dates.append(datetime.fromisoformat(str(row["max_input_source_date"])))
    max_source = max(input_source_dates, default=None)
    leakage_checks = match_id not in all_source_ids and (max_source is None or max_source < cutoff)
    assert leakage_checks

    match_row = {
        "match_id": match_id,
        "match_datetime": cutoff.isoformat(),
        "match_date": str(match["match_date"]),
        "kick_off": str(match.get("kick_off") or ""),
        "stage": stage,
        "home_team_id": home_team_id,
        "home_team": home_team,
        "away_team_id": away_team_id,
        "away_team": away_team,
        "home_goals_90": home_goals,
        "away_goals_90": away_goals,
        "goal_difference_90": goal_difference,
        "actual_90": actual,
        "factor_one_score": round(factor_score, 8),
        "home_directional_score": round(float(factor["team_a_directional_score"]), 8),
        "away_directional_score": round(float(factor["team_b_directional_score"]), 8),
        "predicted_3way": predicted,
        "correct_3way": predicted == actual,
        "correct_decisive": None if actual == "Draw" else outcome_from_difference(factor_score) == actual,
        "baseline_rating_gap": round(baseline_gap, 8),
        "baseline_score": round(baseline_score, 8),
        "baseline_predicted_3way": baseline_predicted,
        "baseline_correct_3way": baseline_predicted == actual,
        "draw_threshold": args.draw_threshold,
        "home_players": len(home_ids),
        "away_players": len(away_ids),
        "direct_history_coverage": round(direct_coverage, 8),
        "informative_coverage": round(informative_coverage, 8),
        "high_confidence_coverage": round(high_coverage, 8),
        "mean_profile_confidence": round(mean_confidence, 8),
        "prediction_confidence": round(prediction_confidence, 8),
        "profile_mix_class": profile_mix_class,
        "history_minutes": round(sum(float(row["history_minutes"]) for row in profile_rows), 4),
        "effective_history_minutes": round(
            sum(float(row["effective_history_minutes"]) for row in profile_rows), 4
        ),
        "source_match_count": len(all_source_ids),
        "source_match_ids": "|".join(str(value) for value in sorted(all_source_ids)),
        "max_source_date": _iso_or_blank(max_source),
        "cutoff_datetime": cutoff.isoformat(),
        "leakage_checks_passed": leakage_checks,
        "directional_symmetry_error": round(
            abs(float(factor["team_a_directional_score"]) + float(factor["team_b_directional_score"])),
            12,
        ),
        "data_status": "OK" if math.isfinite(factor_score) and leakage_checks else "CHECK",
    }

    weight_rows: list[dict[str, Any]] = []
    for side, focal_team, opponent_team, detail_key in (
        ("Team A", home_team, away_team, "team_a_details"),
        ("Team B", away_team, home_team, "team_b_details"),
    ):
        detail = factor[detail_key]
        matrix = detail["matrix_info"]
        focal_ids = matrix["focal_players"]
        opponent_ids = matrix["opponent_players"]
        raw_matrix = matrix["raw_matrix"]
        weight_matrix = matrix["weight_matrix"]
        for i, focal_id_text in enumerate(focal_ids):
            focal_id = int(focal_id_text)
            focal_detail = detail["player_details"][focal_id_text]
            for j, opponent_id_text in enumerate(opponent_ids):
                opponent_id = int(opponent_id_text)
                weight_rows.append(
                    {
                        "match_id": match_id,
                        "match_datetime": cutoff.isoformat(),
                        "focal_side": side,
                        "focal_team": focal_team,
                        "opponent_team": opponent_team,
                        "focal_player_id": focal_id,
                        "focal_player": profile_by_id[focal_id]["player_name"],
                        "focal_rating": profile_by_id[focal_id]["rating"],
                        "focal_profile_source": profile_by_id[focal_id]["profile_source"],
                        "opponent_player_id": opponent_id,
                        "opponent_player": profile_by_id[opponent_id]["player_name"],
                        "opponent_rating": profile_by_id[opponent_id]["rating"],
                        "raw_overlap": float(raw_matrix[i, j]),
                        "normalized_weight": float(weight_matrix[i, j]),
                        "focal_weighted_opponent_rating": float(
                            focal_detail["weighted_opponent_rating"]
                        ),
                        "focal_player_advantage": float(focal_detail["player_advantage"]),
                        "focal_exposure": float(focal_detail["exposure"]),
                    }
                )
    return match_row, profile_rows, source_rows, weight_rows


def _accuracy(rows: Sequence[dict[str, Any]], field: str) -> float | None:
    return sum(bool(row[field]) for row in rows) / len(rows) if rows else None


def summarise_backtest(
    matches: Sequence[dict[str, Any]],
    profiles: Sequence[dict[str, Any]],
    draw_threshold: float,
) -> dict[str, Any]:
    scored = [row for row in matches if row["data_status"] == "OK"]
    decisive = [row for row in scored if row["actual_90"] != "Draw"]
    factor_decisive_correct = sum(bool(row["correct_decisive"]) for row in decisive)
    baseline_decisive_correct = sum(
        outcome_from_difference(float(row["baseline_score"])) == row["actual_90"]
        for row in decisive
    )
    labels = ("Team A", "Draw", "Team B")
    confusion = [
        {
            "actual": actual,
            "predicted": predicted,
            "count": sum(
                row["actual_90"] == actual and row["predicted_3way"] == predicted
                for row in scored
            ),
        }
        for actual in labels
        for predicted in labels
    ]
    sensitivity = []
    candidates = sorted({0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, draw_threshold})
    for candidate in candidates:
        factor_correct = sum(
            threshold_outcome(float(row["factor_one_score"]), candidate) == row["actual_90"]
            for row in scored
        )
        baseline_correct = sum(
            threshold_outcome(float(row["baseline_score"]), candidate) == row["actual_90"]
            for row in scored
        )
        sensitivity.append(
            {
                "draw_threshold": candidate,
                "matches": len(scored),
                "factor_correct": factor_correct,
                "factor_accuracy": factor_correct / len(scored) if scored else None,
                "baseline_correct": baseline_correct,
                "baseline_accuracy": baseline_correct / len(scored) if scored else None,
            }
        )

    mix_metrics = []
    for mix_class in ("player-history", "mixed", "template-heavy"):
        subset = [row for row in scored if row["profile_mix_class"] == mix_class]
        mix_metrics.append(
            {
                "profile_mix_class": mix_class,
                "matches": len(subset),
                "factor_accuracy": _accuracy(subset, "correct_3way"),
                "baseline_accuracy": _accuracy(subset, "baseline_correct_3way"),
                "mean_direct_coverage": (
                    float(np.mean([row["direct_history_coverage"] for row in subset]))
                    if subset
                    else None
                ),
                "mean_profile_confidence": (
                    float(np.mean([row["mean_profile_confidence"] for row in subset]))
                    if subset
                    else None
                ),
            }
        )
    informative_matches = [row for row in scored if float(row["informative_coverage"]) >= 0.50]
    high_confidence_matches = [
        row for row in scored if float(row["high_confidence_coverage"]) >= 0.50
    ]
    profile_count = len(profiles)
    factor_correct = sum(bool(row["correct_3way"]) for row in scored)
    baseline_correct = sum(bool(row["baseline_correct_3way"]) for row in scored)
    factor_scores = [float(row["factor_one_score"]) for row in scored]
    goal_differences = [float(row["goal_difference_90"]) for row in scored]
    return {
        "total_matches": len(matches),
        "scored_matches": len(scored),
        "coverage": len(scored) / len(matches) if matches else None,
        "draw_threshold": draw_threshold,
        "factor_3way_correct": factor_correct,
        "factor_3way_accuracy": factor_correct / len(scored) if scored else None,
        "baseline_3way_correct": baseline_correct,
        "baseline_3way_accuracy": baseline_correct / len(scored) if scored else None,
        "factor_vs_baseline_3way_uplift": (
            (factor_correct - baseline_correct) / len(scored) if scored else None
        ),
        "decisive_matches": len(decisive),
        "factor_decisive_correct": factor_decisive_correct,
        "decisive_sign_accuracy": (
            factor_decisive_correct / len(decisive) if decisive else None
        ),
        "baseline_decisive_correct": baseline_decisive_correct,
        "baseline_decisive_sign_accuracy": (
            baseline_decisive_correct / len(decisive) if decisive else None
        ),
        "factor_vs_baseline_decisive_uplift": (
            (factor_decisive_correct - baseline_decisive_correct) / len(decisive)
            if decisive
            else None
        ),
        "pearson_factor_goal_difference": correlation(factor_scores, goal_differences),
        "spearman_factor_goal_difference": correlation(factor_scores, goal_differences, rank=True),
        "starter_rows": profile_count,
        "starter_direct_history_coverage": (
            sum(bool(row["direct_history"]) for row in profiles) / profile_count
            if profile_count
            else None
        ),
        "starter_informative_coverage": (
            sum(bool(row["informative_history"]) for row in profiles) / profile_count
            if profile_count
            else None
        ),
        "starter_high_confidence_coverage": (
            sum(bool(row["high_confidence_history"]) for row in profiles) / profile_count
            if profile_count
            else None
        ),
        "mean_profile_confidence": (
            float(np.mean([row["profile_confidence"] for row in profiles]))
            if profiles
            else None
        ),
        "mean_match_direct_coverage": (
            float(np.mean([row["direct_history_coverage"] for row in scored])) if scored else None
        ),
        "mean_prediction_confidence": (
            float(np.mean([row["prediction_confidence"] for row in scored])) if scored else None
        ),
        "informative_matches": len(informative_matches),
        "informative_match_factor_accuracy": _accuracy(informative_matches, "correct_3way"),
        "informative_match_baseline_accuracy": _accuracy(
            informative_matches, "baseline_correct_3way"
        ),
        "high_confidence_matches": len(high_confidence_matches),
        "high_confidence_match_factor_accuracy": _accuracy(
            high_confidence_matches, "correct_3way"
        ),
        "high_confidence_match_baseline_accuracy": _accuracy(
            high_confidence_matches, "baseline_correct_3way"
        ),
        "metrics_by_profile_mix": mix_metrics,
        "confusion_matrix": confusion,
        "threshold_sensitivity": sensitivity,
    }


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_static_history(
    config: FetchConfig, args: argparse.Namespace
) -> tuple[list[Observation], list[dict[str, Any]]]:
    history: list[Observation] = []
    source_audit: list[dict[str, Any]] = []
    for spec in STATIC_SOURCES:
        source_matches = sorted(fetch_match_list(spec, config), key=parse_match_datetime)
        # The pre-tournament static boundary is deliberately date-strict.  In
        # particular, no event from 2022-11-20 can enter the first prediction.
        source_matches = [
            match for match in source_matches if parse_match_datetime(match) < STATIC_CUTOFF
        ]
        if args.source_limit:
            source_matches = source_matches[-args.source_limit :]
        assert all(parse_match_datetime(match) < STATIC_CUTOFF for match in source_matches)
        bundles = fetch_bundles(source_matches, config, args.workers, spec.slug)
        source_observations: list[Observation] = []
        for match in source_matches:
            match_id = int(match["match_id"])
            events, lineups = bundles[match_id]
            source_observations.extend(
                build_match_observations(
                    match,
                    events,
                    lineups,
                    spec,
                    "static_pre_wc",
                    args.grid_x,
                    args.grid_y,
                )
            )
        history.extend(source_observations)
        dates = [parse_match_datetime(match) for match in source_matches]
        source_audit.append(
            {
                "source_slug": spec.slug,
                "competition_id": spec.competition_id,
                "season_id": spec.season_id,
                "competition": spec.competition_name,
                "season": spec.season_name,
                "national_teams": spec.national_teams,
                "static_cutoff": STATIC_CUTOFF.isoformat(),
                "matches": len(source_matches),
                "observations": len(source_observations),
                "match_ids": [int(match["match_id"]) for match in source_matches],
                "min_source_date": min(dates).isoformat() if dates else None,
                "max_source_date": max(dates).isoformat() if dates else None,
                "all_dates_strictly_before_cutoff": all(date < STATIC_CUTOFF for date in dates),
            }
        )
        print(
            f"Prepared {spec.slug}: {len(source_matches)} matches, "
            f"{len(source_observations)} player observations"
        )
    return history, source_audit


def rating_rule_rows() -> list[dict[str, Any]]:
    return [
        {
            "feature": feature,
            "points_each": points,
            "description": description,
            "rating_formula": "clip(3,10,6 + impact_points * 90 / max(30, match_minutes))",
        }
        for feature, (points, description) in RATING_RULES.items()
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Leakage-free pre-match Factor One backtest on StatsBomb's open "
            "2022 FIFA World Cup data."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "results" / "world_cup_2022_pre_match",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--matchmind-dir", type=Path, default=DEFAULT_MATCHMIND_DIR)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--request-delay", type=float, default=0.05)
    parser.add_argument("--force", action="store_true", help="Redownload valid cached files.")
    parser.add_argument("--offline", action="store_true", help="Fail instead of downloading cache misses.")
    parser.add_argument(
        "--limit", type=int, default=None, help="Process only the first N chronological target matches."
    )
    parser.add_argument(
        "--source-limit",
        type=int,
        default=None,
        help="Smoke-test with only the most recent N matches from each static source.",
    )
    parser.add_argument("--radius", type=float, default=5.0, help="Factor One radius in metres.")
    parser.add_argument("--mode", choices=("sketch", "diamond", "lens"), default="sketch")
    parser.add_argument("--aggregate", choices=("exposure", "mean", "sum"), default="exposure")
    parser.add_argument("--draw-threshold", type=float, default=DEFAULT_DRAW_THRESHOLD)
    parser.add_argument("--half-life-days", type=float, default=180.0)
    parser.add_argument("--lookback-days", type=float, default=2000.0)
    parser.add_argument(
        "--shrink-minutes",
        type=float,
        default=450.0,
        help="Recency-weighted effective minutes needed for an unshrunk player profile.",
    )
    parser.add_argument("--heatmap-points", type=int, default=120)
    parser.add_argument("--grid-x", type=int, default=14)
    parser.add_argument("--grid-y", type=int, default=10)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    positive = {
        "workers": args.workers,
        "retries": args.retries,
        "radius": args.radius,
        "half_life_days": args.half_life_days,
        "lookback_days": args.lookback_days,
        "shrink_minutes": args.shrink_minutes,
        "heatmap_points": args.heatmap_points,
        "grid_x": args.grid_x,
        "grid_y": args.grid_y,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if args.source_limit is not None and args.source_limit <= 0:
        raise ValueError("--source-limit must be positive")
    if args.request_delay < 0:
        raise ValueError("--request-delay cannot be negative")


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    config = FetchConfig(
        cache_dir=args.cache_dir,
        retries=args.retries,
        request_delay=args.request_delay,
        force=args.force,
        offline=args.offline,
    )
    matchup_factor = load_matchup_advantage_factor(args.matchmind_dir)

    static_history, static_source_audit = prepare_static_history(config, args)
    history_by_player: dict[int, list[Observation]] = defaultdict(list)
    all_history: list[Observation] = list(static_history)
    for observation in static_history:
        history_by_player[observation.player_id].append(observation)

    target_matches_all = sorted(fetch_match_list(TARGET_SOURCE, config), key=parse_match_datetime)
    if len(target_matches_all) != 64:
        raise AssertionError(
            f"Expected 64 matches in the 2022 World Cup source; got {len(target_matches_all)}"
        )
    target_matches = target_matches_all[: args.limit] if args.limit else target_matches_all
    target_bundles = fetch_bundles(target_matches, config, args.workers, TARGET_SOURCE.slug)

    match_rows: list[dict[str, Any]] = []
    player_rows: list[dict[str, Any]] = []
    source_history_rows: list[dict[str, Any]] = []
    opponent_weight_rows: list[dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for index, match in enumerate(target_matches, start=1):
        match_id = int(match["match_id"])
        events, lineups = target_bundles[match_id]
        match_row, profiles, sources, weights = analyse_target_match(
            match,
            events,
            lineups,
            history_by_player,
            all_history,
            matchup_factor,
            args,
        )
        match_rows.append(match_row)
        player_rows.extend(profiles)
        source_history_rows.extend(sources)
        opponent_weight_rows.extend(weights)

        # Only now may this target match become history for later kick-offs.
        rolling_observations = build_match_observations(
            match,
            events,
            lineups,
            TARGET_SOURCE,
            "rolling_world_cup",
            args.grid_x,
            args.grid_y,
        )
        for observation in rolling_observations:
            assert observation.match_id == match_id
            history_by_player[observation.player_id].append(observation)
            all_history.append(observation)

        print(
            f"Predicted {index:>2}/{len(target_matches)}: {match_row['home_team']} "
            f"{match_row['home_goals_90']}-{match_row['away_goals_90']} "
            f"{match_row['away_team']} | Factor {match_row['factor_one_score']:+.3f} | "
            f"{match_row['profile_mix_class']}"
        )
        # Compact checkpoint; a long download/run can resume its audit trail.
        write_csv(args.output_dir / "match_results.csv", match_rows)

    summary = summarise_backtest(match_rows, player_rows, args.draw_threshold)
    rules = rating_rule_rows()
    static_match_ids = sorted(
        {match_id for audit in static_source_audit for match_id in audit["match_ids"]}
    )
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "Leakage-free pre-match walk-forward Factor One backtest",
        "target_competition_id": TARGET_SOURCE.competition_id,
        "target_season_id": TARGET_SOURCE.season_id,
        "target_matches_available": len(target_matches_all),
        "target_matches_processed": len(match_rows),
        "static_cutoff": STATIC_CUTOFF.isoformat(),
        "strict_prediction_boundary": (
            "Official initial starting XI only; every direct/template source is strictly earlier "
            "than target kick-off; target events join rolling history only after prediction."
        ),
        "source_repository": SOURCE_REPOSITORY,
        "source_release": SOURCE_RELEASE,
        "license_note": "Attribute StatsBomb when publishing, sharing, or distributing analysis.",
        "static_sources": static_source_audit,
        "static_source_match_count": len(static_match_ids),
        "static_source_match_ids": static_match_ids,
        "factor_parameters": {
            "radius_metres": args.radius,
            "mode": args.mode,
            "aggregate": args.aggregate,
            "draw_threshold": args.draw_threshold,
        },
        "profile_parameters": {
            "canonical_orientation": "StatsBomb attack left-to-right",
            "target_team_b_rotation": "x=105-x; y=68-y immediately before Factor One",
            "pitch_metres": "105 x 68",
            "density_grid": f"{args.grid_x} x {args.grid_y}",
            "equal_mass_points_per_player": args.heatmap_points,
            "recency_half_life_days": args.half_life_days,
            "lookback_days": args.lookback_days,
            "shrinkage_effective_minutes": args.shrink_minutes,
            "fallback_hierarchy": [
                "player history",
                "team+position pre-WC national template",
                "global position template",
                "generic position density / neutral 6.0",
            ],
        },
        "rating_proxy": {
            "base": 6.0,
            "minimum": 3.0,
            "maximum": 10.0,
            "per_90_denominator_floor_minutes": 30.0,
            "rules": rules,
            "warning": "Transparent event-based proxy; not an official StatsBomb player rating.",
        },
        "known_limitations": [
            "Open-data club history is concentrated in Ligue 1 and Barcelona's La Liga season, so coverage varies by squad.",
            "Lineups are treated as known at prediction time; this is a lineup-time backtest, not an early pre-lineup forecast.",
            "Historical event densities describe on-ball locations, not tracking-data occupancy.",
            "No model parameters or draw threshold are fitted out of sample in this script.",
        ],
    }
    analysis = {
        "metadata": metadata,
        "summary": summary,
        "matches": match_rows,
        "player_profiles": player_rows,
        "source_history": source_history_rows,
        "opponent_weights": opponent_weight_rows,
        "rating_rules": rules,
    }
    write_csv(args.output_dir / "match_results.csv", match_rows)
    write_csv(args.output_dir / "player_profiles.csv", player_rows)
    write_csv(args.output_dir / "source_history.csv", source_history_rows)
    write_csv(args.output_dir / "opponent_weights.csv", opponent_weight_rows)
    write_csv(args.output_dir / "rating_rules.csv", rules)
    (args.output_dir / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nCompleted. Results saved to {args.output_dir.resolve()}")
    if match_rows:
        print(
            f"Coverage {summary['scored_matches']}/{summary['total_matches']}; "
            f"3-way accuracy {summary['factor_3way_accuracy']:.1%}; "
            f"decisive sign accuracy {summary['decisive_sign_accuracy']:.1%}."
        )


if __name__ == "__main__":
    main()
