import numpy as np
import pandas as pd

from matchmind.model import MatchMindModel, _poisson_pmf


def _feat(home_xg, away_xg, hs, as_):
    return pd.DataFrame({
        "match_id": range(len(home_xg)),
        "home_team": [f"H{i}" for i in range(len(home_xg))],
        "away_team": [f"A{i}" for i in range(len(home_xg))],
        "home_score": hs, "away_score": as_,
        "Proj_Home_xG": home_xg, "Proj_Away_xG": away_xg,
        "home_coach_alpha": [0.0] * len(home_xg),
        "away_coach_alpha": [0.0] * len(home_xg),
        "home_matchup_adv": [0.0] * len(home_xg),
    })


def test_poisson_pmf_sums_to_one():
    for lam in (0.1, 1.0, 2.5, 5.0):
        assert abs(_poisson_pmf(lam, 30).sum() - 1.0) < 1e-6


def test_probabilities_sum_to_one():
    feat = _feat([2.5, 0.5], [0.5, 2.5], [3, 0], [0, 3])
    out = MatchMindModel().fit(feat).predict_frame(feat)
    s = out["p_home"] + out["p_draw"] + out["p_away"]
    assert np.allclose(s, 1.0, atol=1e-6)
    ou = out["p_over"] + out["p_under"]
    assert np.allclose(ou, 1.0, atol=1e-6)


def test_directionality():
    feat = _feat([2.5, 0.5], [0.5, 2.5], [3, 0], [0, 3])
    out = MatchMindModel().fit(feat).predict_frame(feat)
    assert out.iloc[0]["p_home"] > out.iloc[0]["p_away"]
    assert out.iloc[1]["p_away"] > out.iloc[1]["p_home"]


def test_over_under_sums_to_one_on_integer_line():
    # Whole-number lines (e.g. 3.0) let a total land exactly on the line; p_over
    # and p_under must still sum to 1 (push mass folded into under), not drop it.
    feat = _feat([1.5, 1.2], [1.2, 1.5], [2, 1], [1, 2])
    for line in (2.0, 3.0, 4.0):
        out = MatchMindModel(ou_line=line).fit(feat).predict_frame(feat)
        ou = out["p_over"] + out["p_under"]
        assert np.allclose(ou, 1.0, atol=1e-6), f"O/U must sum to 1 at line {line}"


def test_over_under_line_effect():
    # High-scoring inputs should push p_over up as the line lowers.
    feat = _feat([2.0] * 4, [2.0] * 4, [2, 3, 2, 4], [2, 1, 3, 2])
    hi = MatchMindModel(ou_line=2.5).fit(feat).predict_frame(feat)["p_over"].mean()
    lo = MatchMindModel(ou_line=4.5).fit(feat).predict_frame(feat)["p_over"].mean()
    assert hi > lo


def test_predict_before_fit_raises():
    feat = _feat([1.0], [1.0], [1], [1])
    try:
        MatchMindModel().predict(feat)
        assert False, "should raise"
    except RuntimeError:
        pass
