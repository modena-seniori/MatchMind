import numpy as np
import pandas as pd

from matchmind import loaders


def _matches():
    return pd.DataFrame([
        {"match_id": 1, "home_team": "A", "away_team": "B", "home_score": 2, "away_score": 0},
        {"match_id": 2, "home_team": "B", "away_team": "A", "home_score": 1, "away_score": 1},
    ])


def test_points_from_scores():
    assert loaders.points_from_scores(2, 0) == (3, 0)
    assert loaders.points_from_scores(0, 2) == (0, 3)
    assert loaders.points_from_scores(1, 1) == (1, 1)


def test_build_coach_input_schema_and_points():
    out = loaders.build_coach_input(_matches())
    assert list(out.columns) == ["manager_id", "squad_value", "points_earned"]
    assert len(out) == 4  # two teams per match
    # A: win (3) + draw (1) = points 3 and 1 present
    a_pts = sorted(out[out["manager_id"] == "A"]["points_earned"].tolist())
    assert a_pts == [1, 3]


def test_build_coach_input_uses_squad_value_map():
    sv = pd.DataFrame({"team": ["A", "B"], "squad_value": [100.0, 50.0]})
    out = loaders.build_coach_input(_matches(), squad_value_map=sv)
    assert set(out["squad_value"].unique()) == {100.0, 50.0}


def test_build_spatial_events_maps_shots():
    shots = pd.DataFrame({"match_id": [1, 1], "team_id": ["A", "B"],
                          "x": [80.0, 20.0], "y": [50.0, 50.0]})
    ev = loaders.build_spatial_events(shots)
    assert list(ev.columns) == ["match_id", "team_id", "action_type", "x_coord", "y_coord"]
    assert (ev["action_type"] == "Shot").all()


def test_build_schedule_with_xg_falls_back_to_goals():
    sched = loaders.build_schedule_with_xg(_matches())
    assert "home_xG_actual" in sched.columns
    # match 1 home scored 2 -> proxy xG 2.0
    row = sched[sched["match_id"] == 1].iloc[0]
    assert row["home_xG_actual"] == 2.0


def test_heatmap_points_weights_hot_cells():
    hm = pd.DataFrame({"x": [10.0, 20.0], "y": [10.0, 20.0], "count": [1, 100]})
    pts = loaders.heatmap_points(hm, weighted=True)
    # the count=100 cell should be repeated more than the count=1 cell
    n_hot = sum(1 for p in pts if p == (20.0, 20.0))
    n_cold = sum(1 for p in pts if p == (10.0, 10.0))
    assert n_hot > n_cold


def test_build_team_bundles_groups_by_team():
    players = pd.DataFrame({"player": ["A_1", "B_1"], "team": ["A", "B"],
                            "rating": [7.0, 6.5]})
    heatmaps = {
        "A_1": pd.DataFrame({"x": [10.0], "y": [10.0], "count": [5]}),
        "B_1": pd.DataFrame({"x": [90.0], "y": [90.0], "count": [5]}),
    }
    bundles = loaders.build_team_heatmaps_and_ratings(players, heatmaps)
    assert set(bundles.keys()) == {"A", "B"}
    assert bundles["A"]["ratings"]["A_1"] == 7.0
    assert bundles["A"]["heatmaps"]["A_1"]  # non-empty point list
