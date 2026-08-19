"""Cache leakage-auditable SofaScore data for a Premier League backtest.

This adapter deliberately reuses the project's ScraperFC transport and the
endpoint conventions documented in ``sofascore_scraper.py``.  It caches:

* the finished match list for a season;
* the raw lineup response for every match (announced XI plus post-match stats);
* the raw per-match heatmap for each starter.

The raw lineup payload contains post-match ratings.  The companion
``premier_league_factor_one_backtest.py`` treats those fields as observations
that become eligible only *after* the match.  At prediction time it reads only
the announced player/team/position/substitute fields from the target match.

Examples
--------
Resume-safe full scrape for the latest completed Premier League season::

    python premier_league_sofascore_scraper.py --season 25/26 --mode all

Only cache the match list and lineups::

    python premier_league_sofascore_scraper.py --season 25/26 --mode lineups

The final round's heatmaps are not needed when the season itself is the test
set, so ``--history-through-round 37`` is the default for a 38-round season.
Pass ``--history-through-round 38`` to retain them as future warm-up data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    import ScraperFC as sfc
    from ScraperFC.utils import botasaurus_browser_get_json
except ImportError:
    sys.exit(
        "ScraperFC is not installed. Install the project requirements first:\n\n"
        "    python -m pip install -r requirements.txt\n"
    )

from sofascore_scraper import API_PREFIX, get_matches


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = SCRIPT_DIR / "data_cache" / "sofascore_premier_league"


def season_slug(season: str) -> str:
    """Return a filesystem-safe season label such as ``25_26``."""

    return season.strip().replace("/", "_").replace("\\", "_")


def read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON without leaving a valid-looking partial cache file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(path)


def fetch_json_cached(
    url: str,
    path: Path,
    *,
    force: bool,
    retries: int,
    request_delay: float,
) -> dict[str, Any]:
    """Fetch one SofaScore JSON response through ScraperFC and cache it."""

    if not force:
        cached = read_json(path)
        if isinstance(cached, dict):
            return cached

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = botasaurus_browser_get_json(url)
            if not isinstance(response, dict):
                raise TypeError(f"Expected JSON object from {url}")
            if "error" in response:
                code = response["error"].get("code", 0)
                reason = response["error"].get("reason", "")
                if code == 403 and reason == "challenge":
                    print(f"  [403 challenge] rate-limited at {url}, cooling down...")
                    time.sleep(min(60.0, 10.0 * (2 ** attempt)))
                    last_error = RuntimeError(f"SofaScore challenge for {url}")
                    continue
                raise RuntimeError(f"SofaScore error for {url}: {response['error']}")
            write_json_atomic(path, response)
            if request_delay:
                time.sleep(request_delay)
            return response
        except Exception as exc:  # ScraperFC can surface browser-specific errors.
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(30.0, 3.0 * (2**attempt)))
    print(f"  [SKIP] {url}: {last_error}")
    return None


def finished_matches(matches: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate and chronologically sort completed league matches."""

    by_id = {
        int(match["id"]): match
        for match in matches
        if match.get("status", {}).get("type") == "finished"
    }
    return sorted(
        by_id.values(),
        key=lambda match: (int(match.get("startTimestamp", 0)), int(match["id"])),
    )


def cache_match_list(
    sofa: sfc.Sofascore,
    season: str,
    league: str,
    season_dir: Path,
    *,
    force: bool,
) -> list[dict[str, Any]]:
    path = season_dir / "matches.json"
    if not force:
        cached = read_json(path)
        if isinstance(cached, list) and cached:
            return finished_matches(cached)

    matches = finished_matches(get_matches(sofa, season, league))
    write_json_atomic(path, matches)
    return matches


def cache_lineups(
    matches: Iterable[dict[str, Any]],
    season_dir: Path,
    *,
    force: bool,
    retries: int,
    request_delay: float,
) -> tuple[int, int]:
    saved = 0
    reused = 0
    selected = list(matches)
    for index, match in enumerate(selected, start=1):
        match_id = int(match["id"])
        path = season_dir / "lineups" / f"{match_id}.json"
        existed = isinstance(read_json(path), dict) and not force
        response = fetch_json_cached(
            f"{API_PREFIX}/event/{match_id}/lineups",
            path,
            force=force,
            retries=retries,
            request_delay=request_delay,
        )
        if not response.get("confirmed", False):
            raise ValueError(f"Lineup is not confirmed for finished match {match_id}")
        if existed:
            reused += 1
        else:
            saved += 1
        if index == 1 or index == len(selected) or index % 25 == 0:
            print(f"  lineups {index}/{len(selected)}")
    return saved, reused


def starting_players(lineup: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the 22 announced starters from a raw lineup response."""

    starters: list[dict[str, Any]] = []
    for side in ("home", "away"):
        for item in lineup.get(side, {}).get("players", []):
            if item.get("substitute") is False:
                starters.append(item)
    return starters


def cache_starter_heatmaps(
    matches: Iterable[dict[str, Any]],
    season_dir: Path,
    *,
    history_through_round: int,
    force: bool,
    retries: int,
    request_delay: float,
) -> tuple[int, int, int, int]:
    saved = 0
    reused = 0
    empty = 0
    skipped = 0
    selected = [
        match
        for match in matches
        if int(match.get("roundInfo", {}).get("round", 0)) <= history_through_round
    ]
    for match_index, match in enumerate(selected, start=1):
        match_id = int(match["id"])
        lineup = read_json(season_dir / "lineups" / f"{match_id}.json")
        if not isinstance(lineup, dict):
            raise FileNotFoundError(
                f"Missing lineup cache for {match_id}; run --mode lineups or all first"
            )
        starters = starting_players(lineup)
        if len(starters) != 22:
            raise ValueError(f"Expected 22 starters for match {match_id}, got {len(starters)}")
        for item in starters:
            player_id = int(item["player"]["id"])
            path = season_dir / "heatmaps" / f"{match_id}_{player_id}.json"
            existed = isinstance(read_json(path), dict) and not force
            response = fetch_json_cached(
                f"{API_PREFIX}/event/{match_id}/player/{player_id}/heatmap",
                path,
                force=force,
                retries=retries,
                request_delay=request_delay,
            )
            if response is None:
                skipped += 1
                continue
            points = response.get("heatmap", [])
            if not isinstance(points, list):
                raise TypeError(f"Invalid heatmap for match={match_id}, player={player_id}")
            empty += int(not points)
            if existed:
                reused += 1
            else:
                saved += 1
        if match_index == 1 or match_index == len(selected) or match_index % 10 == 0:
            print(f"  heatmaps {match_index}/{len(selected)} matches")
    return saved, reused, empty, skipped


def write_manifest(
    path: Path,
    *,
    season: str,
    league: str,
    matches: list[dict[str, Any]],
    history_through_round: int,
) -> None:
    match_ids = [int(match["id"]) for match in matches]
    manifest = {
        "source": "SofaScore via ScraperFC 4.5.0",
        "league": league,
        "season": season,
        "scraped_at_utc": datetime.now(timezone.utc).isoformat(),
        "finished_matches": len(matches),
        "first_start_timestamp": min(
            (int(match["startTimestamp"]) for match in matches), default=None
        ),
        "last_start_timestamp": max(
            (int(match["startTimestamp"]) for match in matches), default=None
        ),
        "history_through_round": history_through_round,
        "match_ids": match_ids,
        "lineup_note": (
            "Raw lineups contain post-match statistics. The backtest only admits "
            "those statistics after the corresponding kickoff batch is predicted."
        ),
        "heatmap_note": (
            "Only prior-match starter heatmaps are features. Target-match heatmaps "
            "are never read before prediction."
        ),
    }
    write_json_atomic(path, manifest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cache Premier League SofaScore inputs for Factor One.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--league", default="England Premier League")
    parser.add_argument("--season", default="25/26")
    parser.add_argument(
        "--mode",
        choices=("matches", "lineups", "heatmaps", "all"),
        default="all",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--history-through-round",
        type=int,
        default=37,
        help="Last round whose heatmaps are needed as future-match history.",
    )
    parser.add_argument("--from-round", type=int, default=1)
    parser.add_argument("--through-round", type=int, default=38)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--request-delay", type=float, default=1.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.from_round <= 0 or args.through_round < args.from_round:
        raise ValueError("Invalid round range")
    if args.history_through_round <= 0:
        raise ValueError("--history-through-round must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if args.request_delay < 0 or args.retries <= 0:
        raise ValueError("Request delay cannot be negative and retries must be positive")

    sofa = sfc.Sofascore()
    season_dir = args.cache_dir / season_slug(args.season)
    matches = cache_match_list(
        sofa,
        args.season,
        args.league,
        season_dir,
        force=args.force and args.mode in ("matches", "all"),
    )
    matches = [
        match
        for match in matches
        if args.from_round
        <= int(match.get("roundInfo", {}).get("round", 0))
        <= args.through_round
    ]
    if args.limit is not None:
        matches = matches[: args.limit]
    print(f"\nSelected {len(matches)} finished matches.")

    if args.mode in ("lineups", "all"):
        saved, reused = cache_lineups(
            matches,
            season_dir,
            force=args.force,
            retries=args.retries,
            request_delay=args.request_delay,
        )
        print(f"Lineups: {saved} fetched, {reused} reused.")

    if args.mode in ("heatmaps", "all"):
        saved, reused, empty, skipped = cache_starter_heatmaps(
            matches,
            season_dir,
            history_through_round=args.history_through_round,
            force=args.force,
            retries=args.retries,
            request_delay=args.request_delay,
        )
        print(f"Heatmaps: {saved} fetched, {reused} reused, {empty} empty, {skipped} skipped.")

    write_manifest(
        season_dir / "manifest.json",
        season=args.season,
        league=args.league,
        matches=matches,
        history_through_round=args.history_through_round,
    )
    print(f"Cache ready: {season_dir.resolve()}")


if __name__ == "__main__":
    main()
