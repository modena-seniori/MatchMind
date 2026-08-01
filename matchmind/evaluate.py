"""Evaluation / backtest metrics for the MatchMind score model.

Provides a time-ordered train/test split (never shuffle football matches -- that
leaks the future) and the standard probabilistic-forecast metrics:

  H/D/A:  accuracy, multiclass log-loss, multiclass Brier score
  Over/Under: hit-rate (accuracy), binary log-loss, Brier

plus a naive baseline (fixed home/draw/away prior) so model lift is visible.
No scikit-learn metrics needed -- all computed from numpy.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np
import pandas as pd

from .model import MatchMindModel

_EPS = 1e-12
_CLASSES = ["home", "draw", "away"]


def actual_result(home_score: float, away_score: float) -> str:
    if home_score > away_score:
        return "home"
    if home_score < away_score:
        return "away"
    return "draw"


def _clip_norm(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def log_loss(y_idx: np.ndarray, proba: np.ndarray) -> float:
    proba = _clip_norm(proba)
    return float(-np.mean(np.log(proba[np.arange(len(y_idx)), y_idx])))


def brier(y_onehot: np.ndarray, proba: np.ndarray) -> float:
    return float(np.mean(np.sum((proba - y_onehot) ** 2, axis=1)))


@dataclass
class Metrics:
    n: int
    result_accuracy: float
    result_log_loss: float
    result_brier: float
    ou_accuracy: float
    ou_log_loss: float
    ou_brier: float

    def pretty(self) -> str:
        return (
            f"n={self.n}\n"
            f"  H/D/A  acc={self.result_accuracy:.3f}  "
            f"logloss={self.result_log_loss:.3f}  brier={self.result_brier:.3f}\n"
            f"  O/U    acc={self.ou_accuracy:.3f}  "
            f"logloss={self.ou_log_loss:.3f}  brier={self.ou_brier:.3f}"
        )


def _result_metrics(feat: pd.DataFrame, proba: np.ndarray) -> tuple:
    y = np.array([actual_result(h, a) for h, a in
                  zip(feat["home_score"], feat["away_score"])])
    y_idx = np.array([_CLASSES.index(r) for r in y])
    onehot = np.eye(3)[y_idx]
    pred_idx = proba.argmax(axis=1)
    acc = float((pred_idx == y_idx).mean())
    return acc, log_loss(y_idx, proba), brier(onehot, proba)


def _ou_metrics(feat: pd.DataFrame, p_over: np.ndarray, line: float) -> tuple:
    total = feat["home_score"].to_numpy(float) + feat["away_score"].to_numpy(float)
    y = (total > line).astype(int)  # 1 = over
    proba2 = np.column_stack([1 - p_over, p_over])  # [under, over]
    y_idx = y
    onehot = np.eye(2)[y_idx]
    acc = float(((p_over >= 0.5).astype(int) == y).mean())
    return acc, log_loss(y_idx, proba2), brier(onehot, proba2)


def evaluate_predictions(feat: pd.DataFrame, preds: pd.DataFrame, line: float = 2.5) -> Metrics:
    """Score a prediction frame against actual scores in ``feat``."""
    proba = preds[["p_home", "p_draw", "p_away"]].to_numpy(float)
    r_acc, r_ll, r_br = _result_metrics(feat, proba)
    o_acc, o_ll, o_br = _ou_metrics(feat, preds["p_over"].to_numpy(float), line)
    return Metrics(len(feat), r_acc, r_ll, r_br, o_acc, o_ll, o_br)


def naive_baseline_metrics(train: pd.DataFrame, test: pd.DataFrame, line: float = 2.5) -> Metrics:
    """Baseline: predict the train-set base rates for every test match."""
    y_train = np.array([actual_result(h, a) for h, a in
                        zip(train["home_score"], train["away_score"])])
    prior = np.array([(y_train == c).mean() for c in _CLASSES])
    prior = _clip_norm(prior.reshape(1, -1)).ravel()
    proba = np.tile(prior, (len(test), 1))

    total_train = train["home_score"].to_numpy(float) + train["away_score"].to_numpy(float)
    over_rate = float((total_train > line).mean())
    p_over = np.full(len(test), over_rate)

    r_acc, r_ll, r_br = _result_metrics(test, proba)
    o_acc, o_ll, o_br = _ou_metrics(test, p_over, line)
    return Metrics(len(test), r_acc, r_ll, r_br, o_acc, o_ll, o_br)


def time_split(feat: pd.DataFrame, test_frac: float = 0.3) -> tuple:
    """Split by match order (assumed chronological by match_id). No shuffle."""
    ordered = feat.sort_values("match_id").reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_frac))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def backtest(feat: pd.DataFrame, test_frac: float = 0.3, line: float = 2.5,
             alpha: float = 1.0) -> Dict[str, Metrics]:
    """Time-split, fit on train, evaluate model vs naive baseline on test."""
    train, test = time_split(feat, test_frac)
    model = MatchMindModel(ou_line=line, alpha=alpha).fit(train)
    preds = model.predict_frame(test)
    return {
        "model": evaluate_predictions(test, preds, line=line),
        "baseline": naive_baseline_metrics(train, test, line=line),
    }
