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


def test_build_squad_depth_computes_gap():
    players = pd.DataFrame({
        "player": [f"P{i}" for i in range(15)] + [f"Q{i}" for i in range(13)],
        "team": ["A"] * 15 + ["B"] * 13,
        "rating": list(range(15, 0, -1)) + list(range(13, 0, -1)),
    })
    depth = loaders.build_squad_depth(players)
    assert set(depth.columns) == {"team", "depth_gap"}
    assert len(depth) == 2
    a_row = depth[depth["team"] == "A"].iloc[0]
    b_row = depth[depth["team"] == "B"].iloc[0]
    # top 11 avg for A: mean(15..5) = 10.0, bench avg: mean(4,3,2,1) = 2.5, gap = 7.5
    assert abs(a_row["depth_gap"] - 7.5) < 1e-6
    # top 11 avg for B: mean(13..3) = 8.0, bench avg: mean(2,1) = 1.5, gap = 6.5
    assert abs(b_row["depth_gap"] - 6.5) < 1e-6


def test_build_squad_depth_skips_small_squads():
    players = pd.DataFrame({
        "player": ["P1", "P2"],
        "team": ["A", "A"],
        "rating": [7.0, 6.0],
    })
    depth = loaders.build_squad_depth(players)
    assert depth.empty


def test_build_home_away_form_leakage_free():
    matches = pd.DataFrame([
        {"match_id": i, "home_team": "A", "away_team": "B",
         "home_score": 3 if i % 2 == 0 else 0, "away_score": 0 if i % 2 == 0 else 2}
        for i in range(20)
    ])
    form = loaders.build_home_away_form(matches, window=10)
    assert list(form.columns) == ["match_id", "home_team_home_ppg", "away_team_away_ppg"]
    assert len(form) == 20
    # first 3 matches: fewer than 3 history -> neutral 1.0
    assert form.iloc[0]["home_team_home_ppg"] == 1.0
    assert form.iloc[2]["home_team_home_ppg"] == 1.0
    # match 3 (index 3): A has 3 prior home matches (W, L, W) -> ppg = (3+0+3)/3 = 2.0
    assert abs(form.iloc[3]["home_team_home_ppg"] - 2.0) < 1e-6


def test_build_home_away_form_separate_venues():
    matches = pd.DataFrame([
        {"match_id": 0, "home_team": "A", "away_team": "B", "home_score": 2, "away_score": 0},
        {"match_id": 1, "home_team": "B", "away_team": "A", "home_score": 0, "away_score": 3},
        {"match_id": 2, "home_team": "A", "away_team": "B", "home_score": 1, "away_score": 1},
        {"match_id": 3, "home_team": "B", "away_team": "A", "home_score": 2, "away_score": 2},
        {"match_id": 4, "home_team": "A", "away_team": "B", "home_score": 3, "away_score": 0},
        {"match_id": 5, "home_team": "B", "away_team": "A", "home_score": 1, "away_score": 0},
    ])
    form = loaders.build_home_away_form(matches, window=10)
    # A's home matches before match 4: match 0 (W=3), match 2 (D=1) -> only 2, still neutral
    assert form.iloc[4]["home_team_home_ppg"] == 1.0
    # B's home matches before match 5: match 1 (L=0), match 3 (D=1) -> only 2, neutral
    assert form.iloc[5]["home_team_home_ppg"] == 1.0
    # A's away matches before match 5: match 1 (W=3), match 3 (D=1) -> only 2, neutral
    assert form.iloc[5]["away_team_away_ppg"] == 1.0

    # extend to get enough history for a non-neutral reading
    extra = pd.DataFrame([
        {"match_id": 6, "home_team": "A", "away_team": "B", "home_score": 2, "away_score": 0},
        {"match_id": 7, "home_team": "B", "away_team": "A", "home_score": 0, "away_score": 1},
        {"match_id": 8, "home_team": "A", "away_team": "B", "home_score": 0, "away_score": 2},
    ])
    all_matches = pd.concat([matches, extra], ignore_index=True)
    form2 = loaders.build_home_away_form(all_matches, window=10)
    # A's home before match 8: match 0 (W=3), match 2 (D=1), match 4 (W=3), match 6 (W=3) -> 4 matches
    # ppg = (3+1+3+3)/4 = 2.5
    assert abs(form2.iloc[8]["home_team_home_ppg"] - 2.5) < 1e-6


def test_build_touch_map_events_basic():
    hm = pd.DataFrame({
        "match_id": [1, 1],
        "player_id": [10, 20],
        "team_id": ["A", "B"],
        "x": [80.0, 20.0],
        "y": [50.0, 50.0],
        "count": [3, 1],
    })
    ev = loaders.build_touch_map_events(hm)
    assert list(ev.columns) == ["match_id", "team_id", "action_type", "x_coord", "y_coord"]
    assert (ev["action_type"] == "Touch").all()
    # count=3 cell repeated 3 times, count=1 cell repeated once -> 4 rows
    assert len(ev) == 4
    assert (ev["team_id"] == "A").sum() == 3
    assert (ev["team_id"] == "B").sum() == 1


def test_build_touch_map_events_with_lineups():
    hm = pd.DataFrame({
        "match_id": [1, 1, 1, 1],
        "player_id": [10, 10, 20, 20],
        "x": [80.0, 70.0, 20.0, 30.0],
        "y": [50.0, 50.0, 50.0, 50.0],
        "count": [1, 1, 1, 1],
    })
    lineups = pd.DataFrame({
        "match_id": [1, 1],
        "player_id": [10, 20],
        "team_id": ["A", "B"],
    })
    ev = loaders.build_touch_map_events(hm, lineups=lineups)
    assert len(ev) == 4
    assert (ev[ev["player_id"] == 10]["team_id"] == "A").all() if "player_id" in ev.columns else True
    assert (ev["team_id"] == "A").sum() == 2
    assert (ev["team_id"] == "B").sum() == 2


def test_build_touch_map_events_requires_team_or_lineups():
    hm = pd.DataFrame({
        "match_id": [1], "player_id": [10],
        "x": [50.0], "y": [50.0], "count": [1],
    })
    try:
        loaders.build_touch_map_events(hm)
        assert False, "should have raised"
    except ValueError:
        pass
