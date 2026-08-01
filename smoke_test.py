"""Offline end-to-end smoke test on SYNTHETIC data.

This does NOT use real Sofascore data -- every number below is randomly
generated purely to prove the full MatchMind pipeline runs without errors when
no internet is available:

    factors (coach + spatial + matchup)  ->  feature assembly  ->  score model
    ->  H/D/A + over/under probabilities.

For real predictions, run `python download_data.py` then `python run_pipeline.py`.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message=".*numexpr.*")
warnings.filterwarnings("ignore", message=".*bottleneck.*")

import numpy as np
import pandas as pd

from matchmind import loaders, pipeline
from matchmind.compat import ensure_sklearn
from matchmind.model import MatchMindModel
from matchmind.evaluate import backtest

RNG = np.random.default_rng(42)
TEAMS = [f"Team_{c}" for c in "ABCDEFGH"]


# Latent team strength drives both squad value and scoring, so coach alpha
# (over/under-performance vs squad value) is a coherent, non-trivial signal.
STRENGTH = {t: s for t, s in zip(TEAMS, np.linspace(0.6, 1.6, len(TEAMS)))}
# One team deliberately punches above its squad value (a "good coach").
OVERPERFORMER = TEAMS[2]


def fake_squad_values() -> pd.DataFrame:
    rows = []
    for t in TEAMS:
        base = 50 + 200 * (STRENGTH[t] - 0.6)  # £m-ish, monotone in strength
        if t == OVERPERFORMER:
            base *= 0.6  # cheap squad -> results will look like coaching alpha
        rows.append({"team": t, "squad_value": float(base)})
    return pd.DataFrame(rows)


def fake_matches(n_double_rounds: int = 3) -> pd.DataFrame:
    """Full double round-robins so each team plays >20 matches (coach factor
    needs >=20 to emit a non-zero alpha)."""
    rows, mid = [], 1000
    for _ in range(n_double_rounds):
        for h in TEAMS:
            for a in TEAMS:
                if h == a:
                    continue
                lam_h = 1.35 * STRENGTH[h] / STRENGTH[a] * 1.1  # home edge
                lam_a = 1.10 * STRENGTH[a] / STRENGTH[h]
                if h == OVERPERFORMER:
                    lam_h *= 1.5  # over-perform relative to (low) squad value
                if a == OVERPERFORMER:
                    lam_a *= 1.5
                rows.append({"match_id": mid, "home_team": h, "away_team": a,
                             "home_score": int(RNG.poisson(lam_h)),
                             "away_score": int(RNG.poisson(lam_a))})
                mid += 1
    return pd.DataFrame(rows)


def fake_events(matches: pd.DataFrame) -> pd.DataFrame:
    """A synthetic full event feed: offensive + defensive actions with x/y.

    Real Sofascore shot maps only give offensive shots; a proper event provider
    gives both. We model both here (with a per-team offensive tilt) so the
    spatial-dominance factor produces *discriminating* xG, which is what it will
    do on real event data. Output matches loaders.build_spatial_events' schema
    plus an action_type column (fed straight to the factor via a passthrough).
    """
    off_acts = ["Pass", "Dribble", "Shot", "Cross", "KeyPass"]
    def_acts = ["Tackle", "Interception", "Clearance", "Block", "Foul"]
    # give each team a latent attacking strength -> shifts its offensive x forward
    tilt = {t: RNG.uniform(0.0, 1.0) for t in TEAMS}
    rows = []
    for _, m in matches.iterrows():
        for team in (m["home_team"], m["away_team"]):
            for _ in range(int(RNG.integers(30, 60))):
                if RNG.random() < 0.55:  # offensive
                    act = RNG.choice(off_acts)
                    x = np.clip(RNG.normal(60 + 25 * tilt[team], 12), 0, 100)
                else:
                    act = RNG.choice(def_acts)
                    x = np.clip(RNG.normal(35, 15), 0, 100)
                rows.append({"match_id": m["match_id"], "team_id": team,
                             "action_type": act,
                             "x_coord": float(x), "y_coord": float(RNG.uniform(0, 100))})
    return pd.DataFrame(rows)


def fake_team_bundles() -> dict:
    player_rows, heatmaps = [], {}
    for t in TEAMS:
        for k in range(11):
            name = f"{t}_p{k}"
            player_rows.append({"player": name, "team": t,
                                "rating": float(RNG.normal(6.8, 0.6))})
            cx, cy = RNG.uniform(20, 80), RNG.uniform(20, 80)
            cells = pd.DataFrame({
                "x": np.clip(RNG.normal(cx, 8, 12), 0, 100),
                "y": np.clip(RNG.normal(cy, 8, 12), 0, 100),
                "count": RNG.integers(1, 20, 12),
            })
            heatmaps[name] = cells
    return loaders.build_team_heatmaps_and_ratings(pd.DataFrame(player_rows), heatmaps)


def main():
    print("=" * 70)
    print("MatchMind SMOKE TEST  --  SYNTHETIC DATA, NOT REAL RESULTS")
    print(f"sklearn backend: {ensure_sklearn()}")
    print("=" * 70)

    matches = fake_matches()
    events = fake_events(matches)
    bundles = fake_team_bundles()
    squad_values = fake_squad_values()
    print(f"synthetic: {len(matches)} matches, {len(events)} events, {len(bundles)} teams")

    feat = pipeline.assemble_features(
        matches, events=events, team_bundles=bundles, squad_value_map=squad_values
    )
    print("\nassembled feature columns:", list(feat.columns))
    print(feat[["home_team", "away_team", "Proj_Home_xG", "Proj_Away_xG",
                "home_coach_alpha", "home_matchup_adv"]].head().round(3).to_string(index=False))

    nonzero_alpha = (feat["home_coach_alpha"].abs() > 1e-9).sum()
    print(f"\ncoach alpha non-zero on {nonzero_alpha}/{len(feat)} rows "
          f"(overperformer = {OVERPERFORMER})")
    print(feat.groupby("home_team")["home_coach_alpha"].first().round(3).to_string())

    model = MatchMindModel().fit(feat)
    out = model.predict_frame(feat)
    prob_sum = (out["p_home"] + out["p_draw"] + out["p_away"]).round(6)
    ou_sum = (out["p_over"] + out["p_under"]).round(6)
    assert (abs(prob_sum - 1.0) < 1e-3).all(), "H/D/A probabilities must sum to 1"
    print("\npredictions (synthetic):")
    print(out[["home_team", "away_team", "lambda_home", "lambda_away",
               "p_home", "p_draw", "p_away", "p_over", "p_under"]].head(8).round(3).to_string(index=False))
    print(f"\nSanity: H/D/A sums in [{prob_sum.min()}, {prob_sum.max()}], "
          f"O/U sums ~= {ou_sum.min()}..{ou_sum.max()} (under includes exactly-2.5-line mass split)")

    print("\n" + "-" * 70)
    print("BACKTEST (time-split, model vs naive baseline)  --  SYNTHETIC DATA")
    print("-" * 70)
    res = backtest(feat, test_frac=0.3)
    print("Model:\n  " + res["model"].pretty().replace("\n", "\n  "))
    print("Baseline:\n  " + res["baseline"].pretty().replace("\n", "\n  "))
    assert res["model"].result_log_loss <= res["baseline"].result_log_loss + 0.05, \
        "model should not be materially worse than the naive base-rate prior"

    print("\nSMOKE TEST PASSED -- pipeline runs end to end.")


if __name__ == "__main__":
    main()
