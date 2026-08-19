import numpy as np
import pandas as pd

from matchmind import pipeline
from matchmind.evaluate import (
    actual_result, log_loss, brier, time_split, backtest, evaluate_predictions,
)
from matchmind.model import MatchMindModel


def _matches(n=40):
    rng = np.random.default_rng(3)
    teams = ["A", "B", "C", "D"]
    rows, mid = [], 0
    for _ in range(n):
        h, a = rng.choice(teams, 2, replace=False)
        rows.append({"match_id": mid, "home_team": h, "away_team": a,
                     "home_score": int(rng.poisson(1.5)),
                     "away_score": int(rng.poisson(1.1))})
        mid += 1
    return pd.DataFrame(rows)


def _events(matches):
    rng = np.random.default_rng(4)
    off = ["Pass", "Shot", "Dribble"]
    deff = ["Tackle", "Clearance", "Foul"]
    rows = []
    for _, m in matches.iterrows():
        for t in (m.home_team, m.away_team):
            for _ in range(20):
                offensive = rng.random() < 0.5
                rows.append({"match_id": m.match_id, "team_id": t,
                             "action_type": rng.choice(off if offensive else deff),
                             "x_coord": float(rng.uniform(0, 100)),
                             "y_coord": float(rng.uniform(0, 100))})
    return pd.DataFrame(rows)


def test_assemble_features_has_all_factor_columns():
    matches = _matches()
    feat = pipeline.assemble_features(matches, events=_events(matches))
    for c in ["Proj_Home_xG", "Proj_Away_xG", "home_coach_alpha",
              "away_coach_alpha", "home_matchup_adv",
              "home_squad_depth", "away_squad_depth",
              "home_team_home_ppg", "away_team_away_ppg"]:
        assert c in feat.columns
    assert len(feat) == len(matches)


def test_assemble_features_neutral_when_no_data():
    matches = _matches()
    feat = pipeline.assemble_features(matches)  # no events/shots/bundles
    assert (feat["Proj_Home_xG"] == 0.0).all()
    assert (feat["home_matchup_adv"] == 0.0).all()
    assert (feat["home_squad_depth"] == 0.0).all()
    assert (feat["away_squad_depth"] == 0.0).all()


def test_assemble_features_squad_depth_populated():
    matches = _matches()
    player_stats = pd.DataFrame({
        "player": [f"P{i}" for i in range(15)] + [f"Q{i}" for i in range(13)],
        "team": ["A"] * 15 + ["B"] * 13,
        "rating": list(range(15, 0, -1)) + list(range(13, 0, -1)),
    })
    feat = pipeline.assemble_features(matches, player_stats=player_stats)
    assert not (feat["home_squad_depth"] == 0.0).all()
    assert not (feat["away_squad_depth"] == 0.0).all()


def test_actual_result():
    assert actual_result(2, 0) == "home"
    assert actual_result(0, 2) == "away"
    assert actual_result(1, 1) == "draw"


def test_log_loss_and_brier_perfect():
    y = np.array([0, 1, 2])
    perfect = np.eye(3)[y]
    assert log_loss(y, perfect) < 1e-6
    assert brier(np.eye(3)[y], perfect) < 1e-12


def test_time_split_no_overlap_and_ordered():
    feat = _matches(30)
    tr, te = time_split(feat, 0.3)
    assert len(tr) + len(te) == len(feat)
    assert tr["match_id"].max() < te["match_id"].min()


def test_backtest_runs_and_returns_metrics():
    matches = _matches(60)
    feat = pipeline.assemble_features(matches, events=_events(matches))
    res = backtest(feat, test_frac=0.3)
    assert set(res.keys()) == {"model", "baseline"}
    for m in res.values():
        assert 0.0 <= m.result_accuracy <= 1.0
        assert m.result_log_loss > 0.0
