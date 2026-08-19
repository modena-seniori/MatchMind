"""End-to-end MatchMind run on cached Sofascore data.

Reads ``data/`` (produced by ``download_data.py``), runs all three factors,
assembles features, fits the score/result model, and prints predictions.

    python run_pipeline.py                 # use ./data
    python run_pipeline.py --data ./data   # explicit

If ``data/`` is empty (e.g. the download step hasn't run because the machine has
no internet), it says so and exits -- it does NOT invent data. For a runnable
demonstration without internet, use ``python smoke_test.py`` instead.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message=".*numexpr.*")
warnings.filterwarnings("ignore", message=".*bottleneck.*")

import argparse
import os

import pandas as pd

from matchmind import loaders, pipeline
from matchmind.model import MatchMindModel


def load_cached(data_dir: str):
    def _maybe(name):
        p = os.path.join(data_dir, name)
        return pd.read_csv(p) if os.path.exists(p) else None

    matches = _maybe("matches.csv")
    if matches is None or matches.empty:
        raise SystemExit(
            f"No matches.csv in {data_dir}. Run `python download_data.py` first "
            "(needs internet), or run `python smoke_test.py` for an offline demo."
        )
    shots = _maybe("shots.csv")
    player_stats = _maybe("player_stats.csv")

    # rebuild per-player heatmaps dict from data/heatmaps/*.csv
    heatmaps_by_player = {}
    hm_dir = os.path.join(data_dir, "heatmaps")
    if player_stats is not None and os.path.isdir(hm_dir):
        for _, r in player_stats.iterrows():
            name = str(r.get("player", ""))
            safe = "".join(c if c.isalnum() else "_" for c in name)
            path = os.path.join(hm_dir, f"{safe}.csv")
            if os.path.exists(path):
                heatmaps_by_player[name] = pd.read_csv(path)

    team_bundles = None
    if player_stats is not None and heatmaps_by_player:
        team_bundles = loaders.build_team_heatmaps_and_ratings(player_stats, heatmaps_by_player)

    return matches, shots, team_bundles, player_stats


def load_touch_maps(sofascore_cache: str | None):
    """Load touch maps and matches from a SofaScore JSON cache directory."""
    if not sofascore_cache or not os.path.isdir(sofascore_cache):
        return None, None, None
    touch_maps, lineups = loaders.load_touch_maps_from_sofascore_cache(sofascore_cache)
    if touch_maps.empty:
        return None, None, None
    cache_matches = loaders.load_matches_from_sofascore_cache(sofascore_cache)
    return touch_maps, lineups, cache_matches if not cache_matches.empty else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sofascore-cache", default=None,
                    help="Path to SofaScore JSON cache (e.g. data_cache/sofascore_premier_league/25_26)")
    ap.add_argument("--ou-line", type=float, default=2.5)
    ap.add_argument("--backtest", action="store_true",
                    help="Time-split, evaluate model vs naive baseline on held-out matches.")
    ap.add_argument("--test-frac", type=float, default=0.3)
    args = ap.parse_args()

    matches, shots, team_bundles, player_stats = load_cached(args.data)
    touch_maps, lineups, cache_matches = load_touch_maps(args.sofascore_cache)
    if cache_matches is not None:
        matches = cache_matches
    n_touch = 0 if touch_maps is None else len(touch_maps)
    print(f"Loaded {len(matches)} matches, "
          f"{0 if shots is None else len(shots)} shots, "
          f"{0 if not team_bundles else len(team_bundles)} team heatmap bundles, "
          f"{n_touch} touch-map points.")

    feat = pipeline.assemble_features(matches, shots=shots, team_bundles=team_bundles,
                                      player_stats=player_stats,
                                      touch_maps=touch_maps, lineups=lineups)

    if args.backtest:
        from matchmind.evaluate import backtest as run_backtest
        res = run_backtest(feat, test_frac=args.test_frac, line=args.ou_line)
        print("\nBACKTEST (time-split, model vs naive baseline):")
        print("Model:\n  " + res["model"].pretty().replace("\n", "\n  "))
        print("Baseline:\n  " + res["baseline"].pretty().replace("\n", "\n  "))

    model = MatchMindModel(ou_line=args.ou_line).fit(feat)
    out = model.predict_frame(feat)

    show = out[["home_team", "away_team", "lambda_home", "lambda_away",
                "p_home", "p_draw", "p_away", "p_over", "p_under",
                "likely_home_goals", "likely_away_goals"]].round(3)
    pd.set_option("display.max_columns", None); pd.set_option("display.width", 200)
    print(show.head(20).to_string(index=False))
    out.to_csv(os.path.join(args.data, "predictions.csv"), index=False)
    print(f"\nSaved predictions.csv ({len(out)} rows) to {args.data}/")


if __name__ == "__main__":
    main()
