"""
squad_depth.py
==============

Measure a team's "squad depth" in a single match as the average-rating gap
between its **starting XI** and its **substitutes**, using Sofascore data
pulled through ScraperFC.

Idea
----
For one match, Sofascore gives every player a match rating plus a flag for
whether they started or were a substitute. The depth metric here is::

    depth_gap = avg(rating of starters) - avg(rating of substitutes who played)

A small (or negative) gap means the players coming off the bench performed
close to — or better than — the starters, i.e. good depth. A large positive
gap means a big drop-off from the first XI to the bench.

Important data caveat
---------------------
Sofascore only assigns a rating to players who actually appeared. Bench
players who never came on have no rating (NaN), so they are excluded from the
substitute average — otherwise the bench would be unfairly dragged down by
unused players.

Run ``python squad_depth.py --match <id_or_url>``.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

try:
    import ScraperFC as sfc
except ImportError:
    sys.exit(
        "ScraperFC is not installed. Install it with:\n\n    pip install ScraperFC\n"
    )


def _coerce_bool(series: pd.Series) -> pd.Series:
    """Sofascore's `substitute` field is a bool; coerce defensively to bool."""
    return series.fillna(False).astype(bool)


def compute_squad_depth(sofa: sfc.Sofascore, match: str | int) -> pd.DataFrame:
    """Compute starter vs substitute average ratings for each team in a match.

    :param match: a Sofascore match id or match URL.
    :returns: DataFrame with one row per team plus an 'Overall' row, columns:
        ['team', 'starters_avg', 'subs_avg', 'depth_gap', 'n_starters',
         'n_subs_played']. Empty DataFrame if the match has no rating data
        (e.g. a fixture that hasn't been played yet).
    """
    df = sofa.scrape_player_match_stats(match)

    required = {"substitute", "rating", "teamName"}
    if df.empty or not required.issubset(df.columns):
        missing = required - set(df.columns)
        print(f"No usable rating data for match {match} (missing: {missing or 'all'}).")
        return pd.DataFrame(
            columns=[
                "team", "starters_avg", "subs_avg", "depth_gap",
                "n_starters", "n_subs_played",
            ]
        )

    df = df.copy()
    df["substitute"] = _coerce_bool(df["substitute"])
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    rows = []
    for team, group in df.groupby("teamName"):
        starters = group[~group["substitute"]]["rating"].dropna()
        # Only substitutes who actually played have a rating.
        subs = group[group["substitute"]]["rating"].dropna()

        starters_avg = round(starters.mean(), 3) if len(starters) else None
        subs_avg = round(subs.mean(), 3) if len(subs) else None
        if starters_avg is not None and subs_avg is not None:
            gap = round(starters_avg - subs_avg, 3)
        else:
            gap = None

        rows.append(
            {
                "team": team,
                "starters_avg": starters_avg,
                "subs_avg": subs_avg,
                "depth_gap": gap,
                "n_starters": int(len(starters)),
                "n_subs_played": int(len(subs)),
            }
        )

    result = pd.DataFrame(rows)

    # Add an 'Overall' row combining both teams (mean of each team's value).
    valid = result.dropna(subset=["depth_gap"])
    if not valid.empty:
        overall = {
            "team": "Overall",
            "starters_avg": round(result["starters_avg"].dropna().mean(), 3),
            "subs_avg": round(result["subs_avg"].dropna().mean(), 3),
            "depth_gap": round(valid["depth_gap"].mean(), 3),
            "n_starters": int(result["n_starters"].sum()),
            "n_subs_played": int(result["n_subs_played"].sum()),
        }
        result = pd.concat([result, pd.DataFrame([overall])], ignore_index=True)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Starter-vs-substitute rating gap (squad depth) for a match.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--match",
        required=True,
        help="Sofascore match id or match URL.",
    )
    parser.add_argument(
        "--save",
        metavar="PATH.csv",
        default=None,
        help="Optional path to save the result as CSV.",
    )
    args = parser.parse_args()

    sofa = sfc.Sofascore()
    result = compute_squad_depth(sofa, args.match)

    if not result.empty:
        print(f"\nSquad depth for match {args.match}:\n")
        print(result.to_string(index=False))

        overall = result[result["team"] == "Overall"]
        if not overall.empty and overall["depth_gap"].iloc[0] is not None:
            gap = overall["depth_gap"].iloc[0]
            print(
                f"\nOverall starter-vs-sub rating gap: {gap:+.3f}"
                "  (smaller = more even depth)"
            )

        if args.save:
            result.to_csv(args.save, index=False)
            print(f"\nSaved to {args.save}")


if __name__ == "__main__":
    main()
