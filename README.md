# MatchMind

## Premier League 2025/26 Factor One backtest

`premier_league_sofascore_scraper.py` caches the 380 finished Premier League
matches, confirmed lineups, post-match SofaScore ratings, and per-starter
single-match heatmaps. It uses the same ScraperFC 4.5.0 transport and SofaScore
endpoints as `sofascore_scraper.py`; valid cache files are reused on later runs.

```bash
python premier_league_sofascore_scraper.py --season 25/26 --mode all
```

`premier_league_factor_one_backtest.py` then performs a strictly chronological
lineup-time backtest. Rounds 1–10 are warm-up history and rounds 11–38 are the
fixed test window. For each target match it:

1. uses only the confirmed starter identities and positions from that match;
2. builds ratings and heatmaps from strictly earlier matches;
3. predicts every match with the same kick-off before appending any result;
4. calls the original `factor_one.py` unchanged;
5. compares Factor One with the same historical ratings without spatial
   weighting.

```bash
python premier_league_factor_one_backtest.py
```

Outputs are written to `results/premier_league_2025_26_factor_one/`:
`predictions.csv`, `player_profiles.csv`, `leakage_audit.csv`, `metrics.json`,
and a Chinese `report.md`. The raw cache records target-match ratings and
heatmaps, but those fields are revealed to the rolling history only after the
entire same-kick-off batch has been predicted.

Regression tests include a target-input canary: changing a target match's
rating or heatmap must not change its prediction.

```bash
python -m unittest test_premier_league_factor_one.py -v
```

## World Cup Factor One experiments

### Pre-match backtest

`pre_match_factor_one_scraper.py` runs Factor One across all 64 matches of the
2022 FIFA World Cup using only information available before each kick-off.
It uses the announced starting XI, pre-tournament StatsBomb event-location
maps, recency-weighted player ratings, and earlier World Cup matches once they
have finished.

```bash
python pre_match_factor_one_scraper.py
```

The default output folder is `results/world_cup_2022_pre_match/`. Raw source
files are cached under `data_cache/statsbomb_pre_match/`, so subsequent runs do
not redownload them.

Because public recent-season club coverage is selective, the scraper records
the source of every player profile and falls back in this order:

1. player-specific history;
2. national-team and position history;
3. global position history;
4. a neutral generic position profile.

The CSV and JSON outputs expose the cut-off time, source match IDs, imputation
flags, effective history minutes, Factor One result, baseline result, and
leakage checks for auditing.

### Retrospective diagnostic

`world_cup_factor_one_scraper.py` uses events from the match being evaluated.
It is useful for understanding the factor, but its results are retrospective
and must not be described as pre-match predictions.

Source: StatsBomb Open Data. Attribute StatsBomb when publishing, sharing, or
distributing the analysis.
