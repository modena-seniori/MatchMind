"""Run MatchMind Factor One on the open 2022 FIFA World Cup dataset.

The existing ``factor_one.py`` needs a heatmap and a numeric rating for every
included player. StatsBomb Open Data supplies complete match events and lineup
intervals, but not a proprietary player rating. This runner therefore:

1. downloads and caches the 64 World Cup matches (competition 43, season 106),
2. uses each player's event locations as a reproducible heatmap,
3. creates a transparent 0-10 event-based rating proxy,
4. rotates the away team into the home team's physical frame and converts the
   120 x 80 StatsBomb grid to a 105 x 68 metre pitch,
5. calls ``matchup_advantage_factor`` from the existing Factor One module, and
6. writes JSON and CSV tables for analysis and Excel reporting.

This is a retrospective diagnostic: the heatmaps and ratings come from the
same match being evaluated. It must not be described as a pre-match forecast.

Examples
--------
Run the full tournament (default)::

    python world_cup_factor_one_scraper.py --output-dir results/world_cup_2022

Fast smoke test::

    python world_cup_factor_one_scraper.py --limit 2 --output-dir results/smoke

The source data is StatsBomb Open Data and must be attributed when results are
shared: https://github.com/statsbomb/open-data
"""

from __future__ import annotations

import argparse
import csv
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
from typing import Any, Iterable

import numpy as np

from factor_one import matchup_advantage_factor


COMPETITION_ID = 43
SEASON_ID = 106
SOURCE_REPOSITORY = "https://github.com/statsbomb/open-data"
SOURCE_RELEASE = "https://statsbomb.com/news/statsbomb-release-free-2022-world-cup-data/"
RAW_ROOT = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
MATCHES_URL = f"{RAW_ROOT}/matches/{COMPETITION_ID}/{SEASON_ID}.json"
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
STATSBOMB_LENGTH = 120.0
STATSBOMB_WIDTH = 80.0
DEFAULT_DRAW_THRESHOLD = 0.10


# Each item is deliberately visible in the output. The weights are a simple,
# reproducible proxy for a match rating, not an official StatsBomb rating.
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

FEATURE_NAMES = list(RATING_RULES)
OFFICIAL_GROUP_ORDER = {
    "A": ["Netherlands", "Senegal", "Ecuador", "Qatar"],
    "B": ["England", "United States", "Iran", "Wales"],
    "C": ["Argentina", "Poland", "Mexico", "Saudi Arabia"],
    "D": ["France", "Australia", "Tunisia", "Denmark"],
    "E": ["Japan", "Spain", "Germany", "Costa Rica"],
    "F": ["Morocco", "Croatia", "Belgium", "Canada"],
    "G": ["Brazil", "Switzerland", "Cameroon", "Serbia"],
    "H": ["Portugal", "South Korea", "Uruguay", "Ghana"],
}


@dataclass(frozen=True)
class FetchConfig:
    cache_dir: Path
    retries: int = 4
    request_delay: float = 0.05
    force: bool = False


def event_url(match_id: int) -> str:
    return f"{RAW_ROOT}/events/{match_id}.json"


def lineup_url(match_id: int) -> str:
    return f"{RAW_ROOT}/lineups/{match_id}.json"


def _download_json(url: str, destination: Path, config: FetchConfig) -> Any:
    if destination.exists() and not config.force:
        with destination.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    destination.parent.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": "MatchMind-WorldCup-Research/1.0",
        "Accept": "application/json",
    }
    last_error: Exception | None = None
    for attempt in range(config.retries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
            data = json.loads(payload.decode("utf-8"))
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(payload)
            temporary.replace(destination)
            if config.request_delay:
                time.sleep(config.request_delay)
            return data
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt + 1 < config.retries:
                time.sleep(1.0 * (2**attempt))
    raise RuntimeError(f"Unable to download {url}: {last_error}")


def fetch_match_bundle(match_id: int, config: FetchConfig) -> tuple[int, list[dict], list[dict]]:
    events = _download_json(
        event_url(match_id), config.cache_dir / "events" / f"{match_id}.json", config
    )
    lineups = _download_json(
        lineup_url(match_id), config.cache_dir / "lineups" / f"{match_id}.json", config
    )
    return match_id, events, lineups


def parse_clock(value: str | None) -> float | None:
    if not value:
        return None
    minutes, seconds = value.split(":", maxsplit=1)
    return float(minutes) + float(seconds) / 60.0


def match_end_minute(events: list[dict]) -> float:
    playable = [
        float(event.get("minute", 0)) + float(event.get("second", 0)) / 60.0
        for event in events
        if int(event.get("period", 0)) <= 4
    ]
    return max(playable, default=90.0)


def build_lineup_index(lineups: list[dict], end_minute: float) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for team in lineups:
        team_id = int(team["team_id"])
        team_name = team["team_name"]
        for player in team.get("lineup", []):
            positions = player.get("positions", [])
            intervals: list[tuple[float, float, str]] = []
            for position in positions:
                start = parse_clock(position.get("from")) or 0.0
                finish = parse_clock(position.get("to"))
                finish = end_minute if finish is None else finish
                intervals.append((start, max(start, finish), position.get("position", "")))
            minutes = sum(finish - start for start, finish, _ in intervals)
            starter = any(p.get("start_reason") == "Starting XI" for p in positions)
            primary_position = ""
            if intervals:
                primary_position = max(intervals, key=lambda item: item[1] - item[0])[2]
            result[int(player["player_id"])] = {
                "player_id": int(player["player_id"]),
                "player_name": player["player_name"],
                "player_nickname": player.get("player_nickname"),
                "jersey_number": player.get("jersey_number"),
                "team_id": team_id,
                "team_name": team_name,
                "starter": starter,
                "minutes": round(minutes, 2),
                "primary_position": primary_position,
            }
    return result


def _is_success(name: str) -> bool:
    lowered = name.lower()
    return "won" in lowered or "success" in lowered or "complete" in lowered


def build_player_inputs(
    events: list[dict],
    lineup_index: dict[int, dict[str, Any]],
    home_team_id: int,
    away_team_id: int,
    minimum_points: int,
) -> tuple[dict[int, dict[str, Any]], dict[int, list[tuple[float, float]]]]:
    stats: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    heatmaps: dict[int, list[tuple[float, float]]] = defaultdict(list)
    player_names: dict[int, str] = {}
    player_teams: dict[int, int] = {}

    for event in events:
        period = int(event.get("period", 0))
        if period > 4:
            continue
        player = event.get("player")
        team = event.get("team")
        if not player or not team:
            continue
        player_id = int(player["id"])
        team_id = int(team["id"])
        player_names[player_id] = player["name"]
        player_teams[player_id] = team_id

        location = event.get("location")
        if isinstance(location, list) and len(location) >= 2:
            raw_x = min(STATSBOMB_LENGTH, max(0.0, float(location[0])))
            raw_y = min(STATSBOMB_WIDTH, max(0.0, float(location[1])))
            # StatsBomb normalizes both teams to attack left-to-right. Rotate
            # Team B 180 degrees so its defenders line up with Team A attackers.
            if team_id == away_team_id:
                raw_x = STATSBOMB_LENGTH - raw_x
                raw_y = STATSBOMB_WIDTH - raw_y
            x_m = raw_x / STATSBOMB_LENGTH * PITCH_LENGTH_M
            y_m = raw_y / STATSBOMB_WIDTH * PITCH_WIDTH_M
            heatmaps[player_id].append((x_m, y_m))

        event_type = event.get("type", {}).get("name", "")
        detail: dict[str, Any]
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
        if card:
            if card == "Yellow Card":
                stats[player_id]["yellow_cards"] += 1
            elif card == "Second Yellow":
                stats[player_id]["second_yellow_cards"] += 1
            elif card == "Red Card":
                stats[player_id]["red_cards"] += 1

    players: dict[int, dict[str, Any]] = {}
    all_player_ids = set(lineup_index) | set(player_names)
    for player_id in all_player_ids:
        base = dict(lineup_index.get(player_id, {}))
        team_id = int(base.get("team_id", player_teams.get(player_id, -1)))
        if team_id not in {home_team_id, away_team_id}:
            continue
        features = {name: float(stats[player_id].get(name, 0.0)) for name in FEATURE_NAMES}
        impact = sum(features[name] * RATING_RULES[name][0] for name in FEATURE_NAMES)
        rating = min(10.0, max(3.0, 6.0 + impact))
        points = len(heatmaps.get(player_id, []))
        appeared = bool(points or float(base.get("minutes", 0.0)) > 0)
        included = appeared and points >= minimum_points
        if not appeared:
            exclusion_reason = "Did not appear"
        elif points < minimum_points:
            exclusion_reason = f"Fewer than {minimum_points} location events"
        else:
            exclusion_reason = ""
        players[player_id] = {
            "player_id": player_id,
            "player_name": base.get("player_name", player_names.get(player_id, str(player_id))),
            "team_id": team_id,
            "team_name": base.get("team_name", ""),
            "starter": bool(base.get("starter", False)),
            "minutes": float(base.get("minutes", 0.0)),
            "primary_position": base.get("primary_position", ""),
            "heatmap_points": points,
            "appeared": appeared,
            "included": included,
            "exclusion_reason": exclusion_reason,
            "impact_points": round(impact, 6),
            "rating": round(rating, 6),
            **features,
        }
    return players, heatmaps


def count_goals(
    events: list[dict], home_team_id: int, away_team_id: int, periods: Iterable[int]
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
            # StatsBomb also emits a paired Own Goal Against event. Count only
            # Own Goal For to avoid adding the same goal twice.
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


def _average_rank(values: list[float]) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        finish = start + 1
        while finish < len(values) and values[order[finish]] == values[order[start]]:
            finish += 1
        rank = (start + 1 + finish) / 2.0
        ranks[order[start:finish]] = rank
        start = finish
    return ranks


def correlation(x: list[float], y: list[float], rank: bool = False) -> float | None:
    if len(x) < 2 or len(y) != len(x):
        return None
    x_values = _average_rank(x) if rank else np.asarray(x, dtype=float)
    y_values = _average_rank(y) if rank else np.asarray(y, dtype=float)
    if np.std(x_values) <= 1e-12 or np.std(y_values) <= 1e-12:
        return None
    return float(np.corrcoef(x_values, y_values)[0, 1])


def official_group_rank(group: str, team_name: str) -> int | None:
    teams = OFFICIAL_GROUP_ORDER.get(group, [])
    return teams.index(team_name) + 1 if team_name in teams else None


def official_group_for_team(team_name: str) -> str:
    return next(
        (group for group, teams in OFFICIAL_GROUP_ORDER.items() if team_name in teams),
        "",
    )


def build_team_rankings(match_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    teams: dict[int, dict[str, Any]] = {}

    def ensure(team_id: int, team_name: str, group: str) -> dict[str, Any]:
        if team_id not in teams:
            teams[team_id] = {
                "team_id": team_id,
                "team": team_name,
                "group": group,
                "group_matches": 0,
                "group_points": 0,
                "group_goals_for": 0,
                "group_goals_against": 0,
                "group_signed_factors": [],
                "all_signed_factors": [],
                "stage_index": 1,
                "stage_reached": "Group Stage",
            }
        return teams[team_id]

    stage_index = {
        "Group Stage": 1,
        "Round of 16": 2,
        "Quarter-finals": 3,
        "Semi-finals": 4,
        "3rd Place Final": 5,
        "Final": 6,
    }
    for row in match_rows:
        home = ensure(row["home_team_id"], row["home_team"], row.get("home_group", ""))
        away = ensure(row["away_team_id"], row["away_team"], row.get("away_group", ""))
        home["all_signed_factors"].append(row["factor_one_score"])
        away["all_signed_factors"].append(-row["factor_one_score"])
        for team in (home, away):
            if stage_index.get(row["stage"], 1) > team["stage_index"]:
                team["stage_index"] = stage_index[row["stage"]]
                team["stage_reached"] = row["stage"]
        if row["stage"] == "Group Stage":
            home["group_matches"] += 1
            away["group_matches"] += 1
            home["group_goals_for"] += row["home_goals_90"]
            home["group_goals_against"] += row["away_goals_90"]
            away["group_goals_for"] += row["away_goals_90"]
            away["group_goals_against"] += row["home_goals_90"]
            home["group_signed_factors"].append(row["factor_one_score"])
            away["group_signed_factors"].append(-row["factor_one_score"])
            if row["home_goals_90"] > row["away_goals_90"]:
                home["group_points"] += 3
            elif row["home_goals_90"] < row["away_goals_90"]:
                away["group_points"] += 3
            else:
                home["group_points"] += 1
                away["group_points"] += 1

    # Final classification supersedes the generic stage index.
    final = next((row for row in match_rows if row["stage"] == "Final"), None)
    third = next((row for row in match_rows if row["stage"] == "3rd Place Final"), None)
    if final:
        winner_id = final["advanced_team_id"]
        loser_id = final["away_team_id"] if winner_id == final["home_team_id"] else final["home_team_id"]
        teams[winner_id]["stage_index"], teams[winner_id]["stage_reached"] = 7, "Champion"
        teams[loser_id]["stage_index"], teams[loser_id]["stage_reached"] = 6, "Runner-up"
    if third:
        winner_id = third["advanced_team_id"]
        loser_id = third["away_team_id"] if winner_id == third["home_team_id"] else third["home_team_id"]
        teams[winner_id]["stage_index"], teams[winner_id]["stage_reached"] = 5, "Third place"
        teams[loser_id]["stage_index"], teams[loser_id]["stage_reached"] = 4, "Fourth place"

    rows: list[dict[str, Any]] = []
    for team in teams.values():
        group_factors = team.pop("group_signed_factors")
        all_factors = team.pop("all_signed_factors")
        group_mean = float(np.mean(group_factors)) if group_factors else None
        full_mean = float(np.mean(all_factors)) if all_factors else None
        group = team.get("group", "") or official_group_for_team(team["team"])
        team["group"] = group
        actual_rank = official_group_rank(group, team["team"])
        rows.append(
            {
                **team,
                "group_goal_difference": team["group_goals_for"] - team["group_goals_against"],
                "group_factor_mean": group_mean,
                "full_tournament_factor_mean": full_mean,
                "actual_group_rank": actual_rank,
                "qualified": bool(actual_rank and actual_rank <= 2),
            }
        )
    for group in OFFICIAL_GROUP_ORDER:
        group_rows = [row for row in rows if row["group"] == group]
        group_rows.sort(key=lambda row: row["group_factor_mean"], reverse=True)
        for predicted_rank, row in enumerate(group_rows, start=1):
            row["factor_group_rank"] = predicted_rank
            row["rank_error"] = predicted_rank - row["actual_group_rank"]
            row["factor_qualifier"] = predicted_rank <= 2
            row["qualifier_correct"] = row["factor_qualifier"] == row["qualified"]
    rows.sort(key=lambda row: (row["group"], row["actual_group_rank"] or 99))
    return rows


def summarise(
    match_rows: list[dict[str, Any]], team_rows: list[dict[str, Any]], threshold: float
) -> dict[str, Any]:
    scored = [row for row in match_rows if row["data_status"] == "OK"]
    decisive = [row for row in scored if row["actual_90"] != "Draw"]
    factor_scores = [row["factor_one_score"] for row in scored]
    goal_differences = [row["goal_difference_90"] for row in scored]
    factor_correct = sum(bool(row["correct_3way"]) for row in scored)
    baseline_correct = sum(bool(row["baseline_correct_3way"]) for row in scored)
    decisive_correct = sum(bool(row["correct_decisive"]) for row in decisive)
    baseline_decisive_correct = sum(
        outcome_from_difference(row["baseline_score"]) == row["actual_90"] for row in decisive
    )
    qualifier_correct = sum(bool(row.get("qualifier_correct")) for row in team_rows)

    confusion = []
    labels = ["Team A", "Draw", "Team B"]
    for actual in labels:
        for predicted in labels:
            confusion.append(
                {
                    "actual": actual,
                    "predicted": predicted,
                    "count": sum(
                        row["actual_90"] == actual and row["predicted_3way"] == predicted
                        for row in scored
                    ),
                }
            )

    sensitivity = []
    for candidate in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        correct = sum(
            threshold_outcome(row["factor_one_score"], candidate) == row["actual_90"]
            for row in scored
        )
        sensitivity.append(
            {
                "draw_threshold": candidate,
                "correct": correct,
                "matches": len(scored),
                "accuracy": correct / len(scored) if scored else None,
            }
        )

    group_factors = [row["group_factor_mean"] for row in team_rows]
    group_points = [row["group_points"] for row in team_rows]
    return {
        "total_matches": len(match_rows),
        "scored_matches": len(scored),
        "coverage": len(scored) / len(match_rows) if match_rows else None,
        "draw_threshold": threshold,
        "factor_3way_accuracy": factor_correct / len(scored) if scored else None,
        "baseline_3way_accuracy": baseline_correct / len(scored) if scored else None,
        "factor_vs_baseline_3way_uplift": (
            (factor_correct - baseline_correct) / len(scored) if scored else None
        ),
        "decisive_sign_accuracy": decisive_correct / len(decisive) if decisive else None,
        "baseline_decisive_sign_accuracy": (
            baseline_decisive_correct / len(decisive) if decisive else None
        ),
        "factor_vs_baseline_decisive_uplift": (
            (decisive_correct - baseline_decisive_correct) / len(decisive) if decisive else None
        ),
        "decisive_matches": len(decisive),
        "pearson_factor_goal_difference": correlation(factor_scores, goal_differences),
        "spearman_factor_goal_difference": correlation(factor_scores, goal_differences, rank=True),
        "spearman_group_factor_points": correlation(group_factors, group_points, rank=True),
        "group_qualifier_accuracy": qualifier_correct / len(team_rows) if team_rows else None,
        "confusion_matrix": confusion,
        "threshold_sensitivity": sensitivity,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def analyse_match(
    match: dict[str, Any],
    events: list[dict],
    lineups: list[dict],
    team_groups: dict[int, str],
    radius: float,
    mode: str,
    aggregate: str,
    threshold: float,
    minimum_points: int,
) -> tuple[dict[str, Any], list[dict], list[dict], list[dict]]:
    match_id = int(match["match_id"])
    home_team_id = int(match["home_team"]["home_team_id"])
    away_team_id = int(match["away_team"]["away_team_id"])
    home_team = match["home_team"]["home_team_name"]
    away_team = match["away_team"]["away_team_name"]
    stage = match["competition_stage"]["name"]
    lineup_index = build_lineup_index(lineups, match_end_minute(events))
    players, heatmaps = build_player_inputs(
        events, lineup_index, home_team_id, away_team_id, minimum_points
    )

    included_home = [
        player_id
        for player_id, player in players.items()
        if player["team_id"] == home_team_id and player["included"]
    ]
    included_away = [
        player_id
        for player_id, player in players.items()
        if player["team_id"] == away_team_id and player["included"]
    ]
    if not included_home or not included_away:
        raise ValueError(f"Match {match_id} has no usable players for one or both teams")

    home_heatmaps = {str(player_id): heatmaps[player_id] for player_id in included_home}
    away_heatmaps = {str(player_id): heatmaps[player_id] for player_id in included_away}
    home_ratings = {str(player_id): players[player_id]["rating"] for player_id in included_home}
    away_ratings = {str(player_id): players[player_id]["rating"] for player_id in included_away}
    factor = matchup_advantage_factor(
        home_heatmaps,
        home_ratings,
        away_heatmaps,
        away_ratings,
        R=radius,
        mode=mode,
        aggregate=aggregate,
    )
    factor_score = float(factor["final_factor_score"])
    baseline_gap = float(np.mean(list(home_ratings.values())) - np.mean(list(away_ratings.values())))
    # Default exposure aggregation makes Factor One approximately twice a
    # weighted rating gap. Double the unweighted gap so the same draw threshold
    # is an apples-to-apples baseline comparison.
    baseline_score = 2.0 * baseline_gap

    home_90, away_90 = count_goals(events, home_team_id, away_team_id, [1, 2])
    home_aet, away_aet = count_goals(events, home_team_id, away_team_id, [1, 2, 3, 4])
    home_pens, away_pens = count_goals(events, home_team_id, away_team_id, [5])
    actual_90 = outcome_from_difference(home_90 - away_90)
    predicted_3way = threshold_outcome(factor_score, threshold)
    baseline_prediction = threshold_outcome(baseline_score, threshold)
    advanced_team_id: int | None = None
    advanced_team = ""
    if stage != "Group Stage":
        if home_aet != away_aet:
            advanced_team_id = home_team_id if home_aet > away_aet else away_team_id
        elif home_pens != away_pens:
            advanced_team_id = home_team_id if home_pens > away_pens else away_team_id
        if advanced_team_id:
            advanced_team = home_team if advanced_team_id == home_team_id else away_team

    data_status = "OK"
    metadata_score_matches = home_aet == int(match["home_score"]) and away_aet == int(match["away_score"])
    if not metadata_score_matches or not math.isfinite(factor_score):
        data_status = "CHECK"
    source_match_url = f"{SOURCE_REPOSITORY}/blob/master/data/events/{match_id}.json"
    match_row = {
        "match_id": match_id,
        "match_date": match["match_date"],
        "kick_off": match.get("kick_off", ""),
        "match_week": match.get("match_week"),
        "stage": stage,
        "home_team_id": home_team_id,
        "home_team": home_team,
        "home_group": team_groups.get(home_team_id, ""),
        "away_team_id": away_team_id,
        "away_team": away_team,
        "away_group": team_groups.get(away_team_id, ""),
        "home_goals_90": home_90,
        "away_goals_90": away_90,
        "goal_difference_90": home_90 - away_90,
        "home_goals_aet": home_aet,
        "away_goals_aet": away_aet,
        "home_penalties": home_pens,
        "away_penalties": away_pens,
        "actual_90": actual_90,
        "advanced_team_id": advanced_team_id,
        "advanced_team": advanced_team,
        "factor_one_score": round(factor_score, 8),
        "home_directional_score": round(float(factor["team_a_directional_score"]), 8),
        "away_directional_score": round(float(factor["team_b_directional_score"]), 8),
        "predicted_advantage": outcome_from_difference(factor_score),
        "draw_threshold": threshold,
        "predicted_3way": predicted_3way,
        "correct_3way": predicted_3way == actual_90,
        "correct_decisive": None if actual_90 == "Draw" else outcome_from_difference(factor_score) == actual_90,
        "baseline_rating_gap": round(baseline_gap, 8),
        "baseline_score": round(baseline_score, 8),
        "baseline_predicted_3way": baseline_prediction,
        "baseline_correct_3way": baseline_prediction == actual_90,
        "home_players_included": len(included_home),
        "away_players_included": len(included_away),
        "home_heatmap_points": sum(len(home_heatmaps[key]) for key in home_heatmaps),
        "away_heatmap_points": sum(len(away_heatmaps[key]) for key in away_heatmaps),
        "directional_symmetry_error": round(
            abs(float(factor["team_a_directional_score"]) + float(factor["team_b_directional_score"])), 12
        ),
        "metadata_score_matches": metadata_score_matches,
        "data_status": data_status,
        "source_url": source_match_url,
    }

    player_rows: list[dict[str, Any]] = []
    for player in players.values():
        if not player["appeared"]:
            continue
        player_rows.append(
            {
                "match_id": match_id,
                "match_date": match["match_date"],
                "stage": stage,
                "team_side": "Team A" if player["team_id"] == home_team_id else "Team B",
                **player,
                "source_url": f"{SOURCE_REPOSITORY}/blob/master/data/lineups/{match_id}.json",
            }
        )

    detail_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    for side_label, focal_team, opponent_team, detail_key in [
        ("Team A", home_team, away_team, "team_a_details"),
        ("Team B", away_team, home_team, "team_b_details"),
    ]:
        detail = factor[detail_key]
        matrix = detail["matrix_info"]
        focal_ids = matrix["focal_players"]
        opponent_ids = matrix["opponent_players"]
        for focal_id in focal_ids:
            item = detail["player_details"][focal_id]
            player_id = int(focal_id)
            detail_rows.append(
                {
                    "match_id": match_id,
                    "stage": stage,
                    "focal_side": side_label,
                    "focal_team": focal_team,
                    "opponent_team": opponent_team,
                    "player_id": player_id,
                    "player_name": players[player_id]["player_name"],
                    "rating": item["rating"],
                    "weighted_opponent_rating": item["weighted_opponent_rating"],
                    "player_advantage": item["player_advantage"],
                    "exposure": item["exposure"],
                }
            )
        raw_matrix = matrix["raw_matrix"]
        weight_matrix = matrix["weight_matrix"]
        for i, focal_id in enumerate(focal_ids):
            for j, opponent_id in enumerate(opponent_ids):
                focal_player_id = int(focal_id)
                opponent_player_id = int(opponent_id)
                weight_rows.append(
                    {
                        "match_id": match_id,
                        "focal_side": side_label,
                        "focal_team": focal_team,
                        "opponent_team": opponent_team,
                        "focal_player_id": focal_player_id,
                        "focal_player": players[focal_player_id]["player_name"],
                        "opponent_player_id": opponent_player_id,
                        "opponent_player": players[opponent_player_id]["player_name"],
                        "raw_overlap": float(raw_matrix[i, j]),
                        "normalized_weight": float(weight_matrix[i, j]),
                    }
                )
    return match_row, player_rows, detail_rows, weight_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MatchMind Factor One on StatsBomb's open 2022 World Cup data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/world_cup_2022"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data_cache/statsbomb_world_cup_2022"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N chronological matches.")
    parser.add_argument("--force", action="store_true", help="Redownload files already present in the cache.")
    parser.add_argument("--radius", type=float, default=5.0, help="Factor One overlap radius in metres.")
    parser.add_argument("--mode", choices=["sketch", "diamond", "lens"], default="sketch")
    parser.add_argument("--aggregate", choices=["exposure", "mean", "sum"], default="exposure")
    parser.add_argument("--draw-threshold", type=float, default=DEFAULT_DRAW_THRESHOLD)
    parser.add_argument("--minimum-heatmap-points", type=int, default=5)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.minimum_heatmap_points < 1:
        raise ValueError("--minimum-heatmap-points must be at least 1")

    fetch_config = FetchConfig(cache_dir=args.cache_dir, force=args.force)
    matches = _download_json(MATCHES_URL, args.cache_dir / "matches.json", fetch_config)
    matches = sorted(matches, key=lambda item: (item["match_date"], item.get("kick_off", "")))
    if args.limit:
        matches = matches[: args.limit]

    team_groups: dict[int, str] = {}
    for match in matches:
        for side in ("home", "away"):
            team = match[f"{side}_team"]
            group = team.get(f"{side}_team_group")
            group = group or official_group_for_team(team[f"{side}_team_name"])
            if group:
                team_groups[int(team[f"{side}_team_id"])] = group

    print(f"Downloading/caching {len(matches)} matches with {args.workers} workers...")
    bundles: dict[int, tuple[list[dict], list[dict]]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(fetch_match_bundle, int(match["match_id"]), fetch_config): int(match["match_id"])
            for match in matches
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            match_id, events, lineups = future.result()
            bundles[match_id] = (events, lineups)
            print(f"  cached {completed:>2}/{len(matches)}: match {match_id}")

    match_rows: list[dict[str, Any]] = []
    player_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, match in enumerate(matches, start=1):
        match_id = int(match["match_id"])
        events, lineups = bundles[match_id]
        match_row, players, details, weights = analyse_match(
            match,
            events,
            lineups,
            team_groups,
            args.radius,
            args.mode,
            args.aggregate,
            args.draw_threshold,
            args.minimum_heatmap_points,
        )
        match_rows.append(match_row)
        player_rows.extend(players)
        detail_rows.extend(details)
        weight_rows.extend(weights)
        print(
            f"  analysed {index:>2}/{len(matches)}: {match_row['home_team']} "
            f"{match_row['home_goals_90']}-{match_row['away_goals_90']} "
            f"{match_row['away_team']} | Factor One {match_row['factor_one_score']:+.3f}"
        )
        # Checkpoint the compact match table after every match.
        write_csv(args.output_dir / "match_results.csv", match_rows)

    team_rows = build_team_rankings(match_rows) if len(matches) == 64 else []
    summary = summarise(match_rows, team_rows, args.draw_threshold)
    rating_rule_rows = [
        {"feature": feature, "points_each": value[0], "description": value[1]}
        for feature, value in RATING_RULES.items()
    ]
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "Retrospective same-match Factor One proof of concept",
        "competition_id": COMPETITION_ID,
        "season_id": SEASON_ID,
        "matches_processed": len(match_rows),
        "factor_parameters": {
            "radius_metres": args.radius,
            "mode": args.mode,
            "aggregate": args.aggregate,
            "draw_threshold": args.draw_threshold,
            "minimum_heatmap_points": args.minimum_heatmap_points,
        },
        "pitch_transform": {
            "source_grid": "120 x 80",
            "target_metres": "105 x 68",
            "away_rotation": "x=120-x; y=80-y before metre conversion",
        },
        "rating_proxy": {
            "base": 6.0,
            "minimum": 3.0,
            "maximum": 10.0,
            "rules": rating_rule_rows,
        },
        "source_repository": SOURCE_REPOSITORY,
        "source_release": SOURCE_RELEASE,
        "license_note": "Attribute StatsBomb when publishing, sharing, or distributing analysis.",
        "leakage_warning": "Same-match heatmaps and ratings are post-match inputs; results are diagnostic, not forecasts.",
    }
    analysis = {
        "metadata": metadata,
        "summary": summary,
        "matches": match_rows,
        "players": player_rows,
        "player_details": detail_rows,
        "opponent_weights": weight_rows,
        "team_rankings": team_rows,
        "rating_rules": rating_rule_rows,
    }
    write_csv(args.output_dir / "match_results.csv", match_rows)
    write_csv(args.output_dir / "player_inputs.csv", player_rows)
    write_csv(args.output_dir / "player_details.csv", detail_rows)
    write_csv(args.output_dir / "opponent_weights.csv", weight_rows)
    write_csv(args.output_dir / "team_rankings.csv", team_rows)
    write_csv(args.output_dir / "rating_rules.csv", rating_rule_rows)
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
