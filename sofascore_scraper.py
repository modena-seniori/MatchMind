"""
sofascore_scraper.py
====================

Examples of pulling different kinds of football data from Sofascore using the
ScraperFC library (https://github.com/oseymour/ScraperFC).

Written against ScraperFC == 4.5.0. Install with::

    pip install ScraperFC

ScraperFC drives a real browser under the hood (botasaurus) to reach the
Sofascore API, so the first call in a process can be slow while the browser
starts up. Be polite: scrape sparingly and cache what you pull.

The Sofascore class exposes two broad families of data:

  League / season level
    - get_valid_seasons(league)              -> {season_name: season_id}
    - get_match_dicts(year, league)          -> list of match dicts
    - scrape_player_league_stats(year, ...)  -> DataFrame of per-player stats
    - scrape_team_league_stats(year, league) -> DataFrame of per-team stats
    - scrape_player_details(year, league)    -> list of SofascorePlayer objects

  Single match level (takes a match id or a Sofascore match URL)
    - get_match_dict(match)                  -> raw match dict
    - get_team_names(match)                  -> (home, away)
    - scrape_match_momentum(match)           -> DataFrame
    - scrape_team_match_stats(match)         -> DataFrame
    - scrape_player_match_stats(match)       -> DataFrame
    - scrape_player_average_positions(match) -> DataFrame
    - scrape_heatmaps(match)                 -> dict of player heatmaps
    - scrape_match_shots(match)              -> DataFrame (shot map)

Run ``python sofascore_scraper.py --help`` to see the available demos.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

try:
    import ScraperFC as sfc
    # ScraperFC's own browser-based JSON fetcher (reaches the Sofascore API the
    # same polite way the library does) and its league -> tournament-id table.
    from ScraperFC.utils import botasaurus_browser_get_json, get_module_comps
except ImportError:
    sys.exit(
        "ScraperFC is not installed. Install it with:\n\n    pip install ScraperFC\n"
    )

API_PREFIX = "https://api.sofascore.com/api/v1"


# Show full DataFrames in the terminal instead of truncating them.
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


# ----------------------------------------------------------------------------
# League / season level data
# ----------------------------------------------------------------------------
def list_seasons(sofa: sfc.Sofascore, league: str) -> dict:
    """Print and return the valid seasons (and their IDs) for a league."""
    seasons = sofa.get_valid_seasons(league)
    print(f"\nValid seasons for '{league}':")
    for name, season_id in seasons.items():
        print(f"  {name:<12} (id={season_id})")
    return seasons


def get_matches(sofa: sfc.Sofascore, year: str, league: str) -> list[dict]:
    """Fetch all match dicts for a league season and print a short summary."""
    matches = sofa.get_match_dicts(year, league)
    print(f"\n{len(matches)} matches found for {league} {year}.")
    for m in matches[:10]:
        home = m["homeTeam"]["name"]
        away = m["awayTeam"]["name"]
        hs = m.get("homeScore", {}).get("current", "-")
        as_ = m.get("awayScore", {}).get("current", "-")
        print(f"  [{m['id']}] {home} {hs}-{as_} {away}")
    if len(matches) > 10:
        print(f"  ... and {len(matches) - 10} more")
    return matches


def player_league_stats(
    sofa: sfc.Sofascore, year: str, league: str, accumulation: str = "total"
) -> pd.DataFrame:
    """Scrape per-player season stats for a whole league.

    ``accumulation`` is one of 'total', 'per90' or 'perMatch'.
    """
    df = sofa.scrape_player_league_stats(year, league, accumulation=accumulation)
    print(f"\nPlayer league stats: {df.shape[0]} players x {df.shape[1]} columns")
    if not df.empty:
        cols = [c for c in ["player", "team", "goals", "assists", "rating"] if c in df.columns]
        top = df.sort_values("goals", ascending=False) if "goals" in df.columns else df
        print(top[cols].head(10).to_string(index=False))
    return df


def team_league_stats(sofa: sfc.Sofascore, year: str, league: str) -> pd.DataFrame:
    """Scrape general per-team season stats for a whole league."""
    df = sofa.scrape_team_league_stats(year, league)
    print(f"\nTeam league stats: {df.shape[0]} teams x {df.shape[1]} columns")
    if not df.empty:
        print(df.head(10).to_string(index=False))
    return df


def player_details(sofa: sfc.Sofascore, year: str, league: str):
    """Scrape biographical details for every player in a league season."""
    players = sofa.scrape_player_details(year, league)
    print(f"\n{len(players)} players found for {league} {year}.")
    for p in players[:10]:
        # SofascorePlayer exposes attributes like name, position, height, etc.
        name = getattr(p, "name", "?")
        position = getattr(p, "position", "?")
        print(f"  {name} ({position})")
    return players


# ----------------------------------------------------------------------------
# Season-level player heatmap
# ----------------------------------------------------------------------------
# ScraperFC's built-in scrape_heatmaps() only covers a single match. The two
# helpers below add a *season* heatmap: Sofascore aggregates every touch a
# player made across a whole competition season at
#   /player/{player_id}/unique-tournament/{tournament_id}/season/{season_id}/heatmap/overall
# which returns a list of {x, y, count} cells on a 0-100 x 0-100 pitch grid.
def find_player_id(sofa: sfc.Sofascore, player_name: str, year: str, league: str) -> int:
    """Look up a Sofascore player ID by name within a league season.

    Convenience wrapper so you can ask for a heatmap by name instead of ID.
    Raises ValueError if the name isn't found (try the exact Sofascore spelling).
    """
    stats = sofa.scrape_player_league_stats(year, league)
    if stats.empty or "player" not in stats.columns:
        raise ValueError(f"No player stats available for {league} {year}.")
    match = stats[stats["player"].str.lower() == player_name.lower()]
    if match.empty:
        # Fall back to a partial match to be forgiving about accents/initials.
        match = stats[stats["player"].str.contains(player_name, case=False, na=False)]
    if match.empty:
        raise ValueError(f"Player '{player_name}' not found in {league} {year}.")
    return int(match["player id"].iloc[0])


def scrape_player_season_heatmap(
    sofa: sfc.Sofascore, player: str | int, year: str, league: str
) -> pd.DataFrame:
    """Scrape a player's season-aggregated heatmap.

    :param player: a numeric Sofascore player ID, or a player name (resolved
        against the league season via find_player_id).
    :returns: DataFrame with columns ['x', 'y', 'count']; one row per pitch
        cell. Empty DataFrame if Sofascore has no heatmap for that season.
    """
    # Resolve a name to an ID if needed.
    if isinstance(player, str) and not player.isdigit():
        player_id = find_player_id(sofa, player, year, league)
    else:
        player_id = int(player)

    # league -> tournament id, and year -> season id (same tables ScraperFC uses).
    tournament_id = get_module_comps("SOFASCORE")[league]["SOFASCORE"]
    season_id = sofa.get_valid_seasons(league)[year]

    url = (
        f"{API_PREFIX}/player/{player_id}/unique-tournament/{tournament_id}"
        f"/season/{season_id}/heatmap/overall"
    )
    response = botasaurus_browser_get_json(url)

    if "error" in response or "points" not in response:
        return pd.DataFrame(columns=["x", "y", "count"])
    return pd.DataFrame(response["points"])


def player_season_heatmap(
    sofa: sfc.Sofascore, player: str | int, year: str, league: str
) -> pd.DataFrame:
    """Scrape + print a short summary of a player's season heatmap."""
    df = scrape_player_season_heatmap(sofa, player, year, league)
    print(f"\nSeason heatmap for '{player}' ({league} {year}): {len(df)} pitch cells")
    if not df.empty:
        # The cell with the highest count is where the player spent most time.
        hottest = df.loc[df["count"].idxmax()]
        print(f"  Hottest cell: x={hottest['x']}, y={hottest['y']}, count={hottest['count']}")
        print(df.head(10).to_string(index=False))
    return df


# ----------------------------------------------------------------------------
# Single match level data
# ----------------------------------------------------------------------------
def match_summary(sofa: sfc.Sofascore, match: str | int) -> None:
    """Print team names plus team and player stats for a single match.

    ``match`` may be a numeric match id or a full Sofascore match URL such as
    'https://www.sofascore.com/.../12436870'.
    """
    home, away = sofa.get_team_names(match)
    print(f"\nMatch: {home} vs {away}")

    momentum = sofa.scrape_match_momentum(match)
    print(f"  Momentum points: {len(momentum)}")

    team_stats = sofa.scrape_team_match_stats(match)
    print(f"  Team stats: {team_stats.shape}")
    if not team_stats.empty:
        print(team_stats.head(15).to_string(index=False))

    player_stats = sofa.scrape_player_match_stats(match)
    print(f"\n  Player stats: {player_stats.shape[0]} players x {player_stats.shape[1]} cols")

    shots = sofa.scrape_match_shots(match)
    print(f"  Shots in match: {len(shots)}")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Demo of scraping Sofascore data with ScraperFC.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--league",
        default="England Premier League",
        help="League name as used by ScraperFC (e.g. 'Spain La Liga').",
    )
    parser.add_argument(
        "--year",
        default="23/24",
        help="Season string as returned by get_valid_seasons (e.g. '23/24').",
    )
    parser.add_argument(
        "--match",
        default=None,
        help="A Sofascore match id or URL for the single-match demos.",
    )
    parser.add_argument(
        "--player",
        default=None,
        help="Player name or Sofascore player id for the season-heatmap demo.",
    )
    parser.add_argument(
        "--demo",
        choices=[
            "seasons",
            "matches",
            "player-stats",
            "team-stats",
            "player-details",
            "player-heatmap",
            "match",
            "all",
        ],
        default="seasons",
        help="Which piece of data to pull.",
    )
    parser.add_argument(
        "--save",
        metavar="PATH.csv",
        default=None,
        help="Optional path to save the resulting DataFrame as CSV.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    sofa = sfc.Sofascore()
    result: pd.DataFrame | None = None

    if args.demo in ("seasons", "all"):
        list_seasons(sofa, args.league)

    if args.demo in ("matches", "all"):
        get_matches(sofa, args.year, args.league)

    if args.demo in ("player-stats", "all"):
        result = player_league_stats(sofa, args.year, args.league)

    if args.demo in ("team-stats", "all"):
        result = team_league_stats(sofa, args.year, args.league)

    if args.demo in ("player-details", "all"):
        player_details(sofa, args.year, args.league)

    if args.demo in ("player-heatmap", "all"):
        if args.player is None:
            print("\nSkipping heatmap demo: pass --player <name_or_id> to run it.")
        else:
            result = player_season_heatmap(sofa, args.player, args.year, args.league)

    if args.demo in ("match", "all"):
        if args.match is None:
            print("\nSkipping match demo: pass --match <id_or_url> to run it.")
        else:
            match_summary(sofa, args.match)

    if args.save and result is not None and not result.empty:
        result.to_csv(args.save, index=False)
        print(f"\nSaved {len(result)} rows to {args.save}")


if __name__ == "__main__":
    main()
