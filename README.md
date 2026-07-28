# MatchMind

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
