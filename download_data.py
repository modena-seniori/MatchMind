"""Download every piece of Sofascore data the MatchMind factors need.

Run this once (requires internet + ``pip install ScraperFC``); it caches CSVs
into ``data/`` so the rest of the pipeline runs fully offline.

    python download_data.py --league "England Premier League" --year 23/24

What it pulls, and which factor consumes it:

  matches.csv        [match_id, home_team, away_team, home_score, away_score,
                      home_xG_actual, away_xG_actual]      -> coach + spatial + model target
  team_stats.csv     per-team season stats                 -> features / diagnostics
  player_stats.csv   [player, team, rating, ...]           -> matchup ratings
  shots.csv          [match_id, team_id, x, y, ...]        -> spatial events
  heatmaps/<pid>.csv [x, y, count] per player              -> matchup heatmaps

Every network call is wrapped so a blocked environment produces a clear message
instead of a stack trace. Nothing here is fabricated: if a call fails, that file
is simply skipped and reported.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message=".*numexpr.*")
warnings.filterwarnings("ignore", message=".*bottleneck.*")

import argparse
import os
import sys
import time

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _import_scraperfc():
    try:
        import ScraperFC as sfc  # noqa
        from ScraperFC.utils import botasaurus_browser_get_json, get_module_comps  # noqa
        return sfc, botasaurus_browser_get_json, get_module_comps
    except ImportError:
        sys.exit(
            "ScraperFC is not installed / importable.\n"
            "  pip install ScraperFC==4.5.0\n"
            "This step needs outbound internet access to Sofascore."
        )


def _safe(label, fn, *a, **k):
    """Run a scrape, returning (df_or_none). Never raises: reports and continues."""
    try:
        out = fn(*a, **k)
        print(f"  [ok]   {label}")
        return out
    except Exception as e:  # network blocked, empty season, etc.
        print(f"  [skip] {label}: {type(e).__name__}: {str(e)[:100]}")
        return None


def download(league: str, year: str, max_matches: int | None, sleep: float) -> None:
    sfc, get_json, get_module_comps = _import_scraperfc()
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "heatmaps"), exist_ok=True)
    sofa = sfc.Sofascore()

    # 1) match schedule + scores (+ xG if present in the match dict)
    match_dicts = _safe("match dicts", sofa.get_match_dicts, year, league) or []
    rows = []
    for m in match_dicts:
        rows.append(
            {
                "match_id": m.get("id"),
                "home_team": m.get("homeTeam", {}).get("name"),
                "away_team": m.get("awayTeam", {}).get("name"),
                "home_score": m.get("homeScore", {}).get("current"),
                "away_score": m.get("awayScore", {}).get("current"),
                "home_xG_actual": m.get("homeScore", {}).get("xg"),
                "away_xG_actual": m.get("awayScore", {}).get("xg"),
            }
        )
    matches = pd.DataFrame(rows).dropna(subset=["home_score", "away_score"])
    if not matches.empty:
        matches.to_csv(os.path.join(DATA_DIR, "matches.csv"), index=False)
        print(f"  saved matches.csv ({len(matches)} rows)")

    # 2) season-level team + player stats
    team_stats = _safe("team league stats", sofa.scrape_team_league_stats, year, league)
    if team_stats is not None and not team_stats.empty:
        team_stats.to_csv(os.path.join(DATA_DIR, "team_stats.csv"), index=False)

    player_stats = _safe("player league stats", sofa.scrape_player_league_stats, year, league)
    if player_stats is not None and not player_stats.empty:
        player_stats.to_csv(os.path.join(DATA_DIR, "player_stats.csv"), index=False)

    # 3) per-match shot maps -> spatial event proxy
    ids = list(matches["match_id"]) if not matches.empty else []
    if max_matches:
        ids = ids[:max_matches]
    all_shots = []
    for mid in ids:
        shots = _safe(f"shots {mid}", sofa.scrape_match_shots, int(mid))
        if shots is not None and not shots.empty:
            shots = shots.copy()
            shots["match_id"] = mid
            all_shots.append(shots)
        time.sleep(sleep)
    if all_shots:
        pd.concat(all_shots, ignore_index=True).to_csv(
            os.path.join(DATA_DIR, "shots.csv"), index=False
        )
        print(f"  saved shots.csv ({sum(len(s) for s in all_shots)} shots)")

    # 4) per-player season heatmaps (matchup factor)
    if player_stats is not None and not player_stats.empty and "player" in player_stats.columns:
        from sofascore_scraper import scrape_player_season_heatmap

        names = player_stats["player"].dropna().unique().tolist()
        if max_matches:  # reuse the cap to keep polite when smoke-testing
            names = names[: max_matches * 25]
        saved = 0
        for name in names:
            hm = _safe(f"heatmap {name}", scrape_player_season_heatmap, sofa, name, year, league)
            if hm is not None and not hm.empty:
                safe_name = "".join(c if c.isalnum() else "_" for c in str(name))
                hm.to_csv(os.path.join(DATA_DIR, "heatmaps", f"{safe_name}.csv"), index=False)
                saved += 1
            time.sleep(sleep)
        print(f"  saved {saved} player heatmaps")

    print("\nDone. Cached data is in ./data/. Now run: python run_pipeline.py")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download Sofascore data for MatchMind factors.")
    p.add_argument("--league", default="England Premier League")
    p.add_argument("--year", default="23/24")
    p.add_argument("--max-matches", type=int, default=None,
                   help="Cap matches (and heatmaps) for a quick/polite pull.")
    p.add_argument("--sleep", type=float, default=1.0, help="Seconds between calls.")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    download(args.league, args.year, args.max_matches, args.sleep)
