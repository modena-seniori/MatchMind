# MatchMind

Football match-outcome prediction that combines several independent **factors**
into a single score/result model. Data comes from Sofascore (via
[ScraperFC](https://github.com/oseymour/ScraperFC)); the model regresses
home/away goals and turns them into **exact-score, H/D/A, and over/under**
probabilities via an independent-Poisson goal model.

## Architecture

```
Sofascore (ScraperFC)                 factors (unmodified algorithms)
        |                                       |
   download_data.py  ──►  data/*.csv  ──►  matchmind/loaders.py
                                                |   (adapt to each factor's schema)
                                                ▼
                                        matchmind/pipeline.py
                                       (run every factor, join on match_id)
                                                ▼
                                     one per-match feature table
                                                ▼
                                        matchmind/model.py
                        Ridge goal regression ► Poisson scoreline grid
                                                ▼
                     P(home/draw/away), P(over/under), likely exact score
```

### The factors

| File | Factor | Produces | Needs |
|------|--------|----------|-------|
| `factor_one.py` | Heatmap-overlap **matchup advantage** | `home_matchup_adv` | per-team `{player: heatmap}` + `{player: rating}` |
| `factor_couch_coach.py` | **Coach alpha** (over/under-performance vs squad value) | `home/away_coach_alpha` | `manager_id, squad_value, points_earned` |
| `factor_couch_spatial.py` | **Spatial dominance → xG** | `Proj_Home_xG`, `Proj_Away_xG` | event feed `match_id, team_id, action_type, x_coord, y_coord` |

The factor algorithms are consumed **as-is**. Everything that reshapes Sofascore
data into their expected inputs lives in `matchmind/loaders.py`.

## Install

```bash
pip install -r requirements.txt
```

`scikit-learn` is **optional**: if it isn't importable, MatchMind transparently
falls back to a numpy/scipy-backed `LinearRegression`/`Ridge`
(`matchmind/_sklearn_fallback/`, activated only when the real package is
missing) so the whole pipeline still runs. `ScraperFC` is only needed for the
download step.

## Usage

### 1. Download data (needs internet)

```bash
python download_data.py --league "England Premier League" --year 23/24
# optional: --max-matches 20  (quick, polite pull)
```

Caches `matches.csv`, `team_stats.csv`, `player_stats.csv`, `shots.csv`, and
`heatmaps/<player>.csv` into `data/`.

### 2. Run predictions

```bash
python run_pipeline.py                 # predictions.csv in data/
python run_pipeline.py --backtest      # + time-split evaluation vs baseline
```

### 3. Offline demo (no internet, synthetic data)

```bash
python smoke_test.py
```

Proves the full chain — all three factors → feature assembly → score model →
H/D/A + over/under + backtest — runs end to end. **All numbers are synthetic**
and clearly labelled; use `run_pipeline.py` for real predictions.

## Evaluation

`matchmind/evaluate.py` provides a **time-ordered** train/test split (never
shuffle matches — that leaks the future) and reports accuracy, log-loss, and
Brier score for both H/D/A and over/under, against a naive base-rate baseline so
model lift is visible.

## Tests

```bash
python run_tests.py     # uses pytest if present, else a built-in runner
```

Covers the sklearn shim math, the loaders' schema adaptation, the model's
Poisson math / directionality / probability normalisation, and the
pipeline + evaluation harness.

## Notes on data limitations

Sofascore/ScraperFC exposes shot maps and heatmaps, **not** a full Opta-style
event stream. The spatial factor is therefore fed a shots-based offensive proxy
by default (`loaders.build_spatial_events`); pass a richer `events` DataFrame to
`pipeline.assemble_features(..., events=...)` when a fuller feed is available and
the factor's defensive-zone signal becomes meaningful with no code changes.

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
