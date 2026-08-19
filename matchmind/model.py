"""Score / result model: xG-driven goal regression -> Poisson -> H/D/A + O/U.

Chosen target (per project decision): regress home & away goals from the factor
features, then derive result and over/under probabilities from the projected
scoreline via an independent-Poisson goal model.

Pipeline:
  1. Ridge-regress ``home_score`` and ``away_score`` on the factor features to get
     expected goals lambda_home, lambda_away for each match.
  2. Build a Poisson-Poisson scoreline grid P(i home goals, j away goals).
  3. Collapse the grid into:
       - P(home win), P(draw), P(away win)
       - P(over), P(under)  (line configurable; under is the complement of over,
         so a whole-number line's push mass folds into under and the two sum to 1)
       - most-likely exact scoreline and expected total goals.

Uses the sklearn Ridge that ``matchmind.compat`` guarantees (real or fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pandas as pd

from .compat import ensure_sklearn

ensure_sklearn()
from sklearn.linear_model import Ridge  # noqa: E402

FEATURE_COLS: List[str] = [
    "Proj_Home_xG",
    "Proj_Away_xG",
    "home_coach_alpha",
    "away_coach_alpha",
    "home_matchup_adv",
    "home_squad_depth",
    "away_squad_depth",
    "home_team_home_ppg",
    "away_team_away_ppg",
]


def _poisson_pmf(lam: float, kmax: int) -> np.ndarray:
    """P(X=k) for k=0..kmax under Poisson(lam), no scipy dependency required."""
    lam = max(float(lam), 1e-6)
    ks = np.arange(kmax + 1)
    logp = -lam + ks * np.log(lam) - np.array([np.sum(np.log(np.arange(1, k + 1))) for k in ks])
    return np.exp(logp)


@dataclass
class ScorePrediction:
    match_id: object
    home_team: str
    away_team: str
    lambda_home: float
    lambda_away: float
    p_home: float
    p_draw: float
    p_away: float
    p_over: float
    p_under: float
    exp_total: float
    likely_home_goals: int
    likely_away_goals: int

    def result(self) -> str:
        return max(
            [("Home", self.p_home), ("Draw", self.p_draw), ("Away", self.p_away)],
            key=lambda t: t[1],
        )[0]


class MatchMindModel:
    """Fit goal-expectation regressors and turn them into scoreline probabilities."""

    def __init__(self, alpha: float = 1.0, ou_line: float = 2.5, kmax: int = 10,
                 feature_cols: Sequence[str] = FEATURE_COLS):
        self.alpha = alpha
        self.ou_line = ou_line
        self.kmax = kmax
        self.feature_cols = list(feature_cols)
        self.reg_home = Ridge(alpha=alpha)
        self.reg_away = Ridge(alpha=alpha)
        self._fitted = False

    def _X(self, feat: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.feature_cols if c in feat.columns]
        if not cols:
            raise ValueError("None of the expected feature columns are present.")
        self._used_cols = cols
        return feat[cols].fillna(0.0).to_numpy(dtype=float)

    def fit(self, feat: pd.DataFrame) -> "MatchMindModel":
        if "home_score" not in feat or "away_score" not in feat:
            raise ValueError("fit() needs home_score/away_score targets.")
        X = self._X(feat)
        self.reg_home.fit(X, feat["home_score"].to_numpy(float))
        self.reg_away.fit(X, feat["away_score"].to_numpy(float))
        self._fitted = True
        return self

    def _scoreline_grid(self, lam_h: float, lam_a: float) -> np.ndarray:
        ph = _poisson_pmf(lam_h, self.kmax)
        pa = _poisson_pmf(lam_a, self.kmax)
        grid = np.outer(ph, pa)
        return grid / grid.sum()

    def predict(self, feat: pd.DataFrame) -> List[ScorePrediction]:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
        X = self._X(feat)
        lam_h = np.clip(self.reg_home.predict(X), 0.02, None)
        lam_a = np.clip(self.reg_away.predict(X), 0.02, None)

        preds: List[ScorePrediction] = []
        for i, (_, row) in enumerate(feat.iterrows()):
            grid = self._scoreline_grid(lam_h[i], lam_a[i])
            p_home = float(np.tril(grid, -1).sum())   # home goals > away goals
            p_away = float(np.triu(grid, 1).sum())    # away goals > home goals
            p_draw = float(np.trace(grid))

            totals = np.add.outer(np.arange(self.kmax + 1), np.arange(self.kmax + 1))
            p_over = float(grid[totals > self.ou_line].sum())
            # Under is the complement of over so the two always sum to 1. For a
            # half-integer line (e.g. 2.5) no total can land exactly on the line,
            # so this equals sum(totals < line). For a whole-number line (e.g.
            # 3.0) any exactly-on-the-line ("push") mass is folded into under,
            # keeping p_over + p_under == 1 rather than silently dropping it.
            p_under = 1.0 - p_over

            hj, aj = np.unravel_index(np.argmax(grid), grid.shape)
            exp_total = float(lam_h[i] + lam_a[i])

            preds.append(
                ScorePrediction(
                    match_id=row.get("match_id"),
                    home_team=str(row.get("home_team", "")),
                    away_team=str(row.get("away_team", "")),
                    lambda_home=float(lam_h[i]),
                    lambda_away=float(lam_a[i]),
                    p_home=p_home, p_draw=p_draw, p_away=p_away,
                    p_over=p_over, p_under=p_under,
                    exp_total=exp_total,
                    likely_home_goals=int(hj), likely_away_goals=int(aj),
                )
            )
        return preds

    def predict_frame(self, feat: pd.DataFrame) -> pd.DataFrame:
        preds = self.predict(feat)
        return pd.DataFrame([p.__dict__ for p in preds])
