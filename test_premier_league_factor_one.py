"""Regression tests for MatchMind Factor One and the Premier League backtest.

The file is deliberately compatible with both::

    python -m unittest test_premier_league_factor_one.py -v
    pytest test_premier_league_factor_one.py -q

The mathematical tests import the project's original ``factor_one.py`` without
modifying it.  The offline-pipeline tests use the following small,
pure API contract in ``premier_league_factor_one_backtest.py``:

``sofascore_xy_to_metres(x, y) -> (x_metres, y_metres)``
    Convert SofaScore's 0-100 by 0-100 coordinates to a 105 m by 68 m pitch.

``sofascore_heatmap_to_equal_mass_points(heatmap, point_count) -> list[(x, y)]``
    Accept either repeated ``{"x", "y"}`` touch points or compact
    ``{"x", "y", "count"}`` cells.  Return exactly ``point_count``
    deterministic, equal-mass points in metres.

``group_matches_by_kickoff(matches) -> list[list[match]]``
    Sort chronologically and keep every identical ``startTimestamp`` in one
    batch.  A walk-forward runner must predict a complete batch before adding
    any member of that batch to history.

``run_walk_forward_records(records, *, factor_func, heatmap_point_count,
minimum_history_matches) -> list[dict]``
    Pure offline core over normalized records.  Each record has match metadata
    plus ``players`` containing the announced starter identity and the
    post-match rating/heatmap observation.  Target starter identity may be used
    at prediction time; its target-match rating and heatmap may only be appended
    after every match at that kickoff has been predicted.

The offline class is skipped while that module does not exist.  Once the module
is added, a missing or incompatible public function is a test failure rather
than a silent skip.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import os
import statistics
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterable


WORK_DIR = Path(__file__).resolve().parent
MATCHMIND_DIR = Path(
    os.environ.get("MATCHMIND_DIR", str(WORK_DIR))
)
FACTOR_ONE_PATH = MATCHMIND_DIR / "factor_one.py"
BACKTEST_PATH = Path(
    os.environ.get(
        "MATCHMIND_PL_BACKTEST",
        str(WORK_DIR / "premier_league_factor_one_backtest.py"),
    )
)


def _load_module(path: Path, module_name: str) -> ModuleType:
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FACTOR_ONE = _load_module(FACTOR_ONE_PATH, "_matchmind_factor_one_under_test")


def _assert_nested_close(
    case: unittest.TestCase,
    left: Iterable[Iterable[float]],
    right: Iterable[Iterable[float]],
    *,
    rel_tol: float = 1e-12,
    abs_tol: float = 1e-12,
) -> None:
    left_rows = [list(row) for row in left]
    right_rows = [list(row) for row in right]
    case.assertEqual(len(left_rows), len(right_rows))
    for left_row, right_row in zip(left_rows, right_rows):
        case.assertEqual(len(left_row), len(right_row))
        for left_value, right_value in zip(left_row, right_row):
            case.assertTrue(
                math.isclose(
                    float(left_value),
                    float(right_value),
                    rel_tol=rel_tol,
                    abs_tol=abs_tol,
                ),
                msg=f"{left_value!r} != {right_value!r}",
            )


class FactorOneMathematicsTests(unittest.TestCase):
    """Pin the invariants of the unmodified Factor One implementation."""

    def setUp(self) -> None:
        # Keep every player active while making pair overlaps non-uniform.
        self.team_a_heatmaps = {
            "a1": [(50.0, 30.0), (52.0, 31.0), (54.0, 33.0)],
            "a2": [(57.0, 35.0), (58.0, 36.0), (59.0, 36.0)],
            "a3": [(48.0, 37.0), (49.0, 38.0), (51.0, 39.0)],
        }
        self.team_b_heatmaps = {
            "b1": [(51.0, 31.0), (53.0, 32.0), (55.0, 34.0)],
            "b2": [(56.0, 36.0), (58.0, 37.0), (60.0, 38.0)],
        }
        self.team_a_ratings = {"a1": 7.8, "a2": 6.4, "a3": 7.1}
        self.team_b_ratings = {"b1": 6.7, "b2": 7.4}

    def _factor(self, mode: str = "sketch") -> dict[str, Any]:
        return FACTOR_ONE.matchup_advantage_factor(
            self.team_a_heatmaps,
            self.team_a_ratings,
            self.team_b_heatmaps,
            self.team_b_ratings,
            R=5.0,
            mode=mode,
            aggregate="exposure",
        )

    def test_sketch_and_diamond_have_identical_normalized_factor(self) -> None:
        sketch = self._factor("sketch")
        diamond = self._factor("diamond")

        self.assertAlmostEqual(
            sketch["final_factor_score"], diamond["final_factor_score"], places=12
        )
        self.assertAlmostEqual(
            sketch["team_a_directional_score"],
            diamond["team_a_directional_score"],
            places=12,
        )
        self.assertAlmostEqual(
            sketch["team_b_directional_score"],
            diamond["team_b_directional_score"],
            places=12,
        )

        sketch_raw = sketch["team_a_details"]["matrix_info"]["raw_matrix"]
        diamond_raw = diamond["team_a_details"]["matrix_info"]["raw_matrix"]
        _assert_nested_close(
            self,
            diamond_raw,
            [[2.0 * float(value) for value in row] for row in sketch_raw],
        )
        _assert_nested_close(
            self,
            sketch["team_a_details"]["matrix_info"]["weight_matrix"],
            diamond["team_a_details"]["matrix_info"]["weight_matrix"],
        )

    def test_exposure_directional_scores_are_exact_opposites(self) -> None:
        result = self._factor()
        home = float(result["team_a_directional_score"])
        away = float(result["team_b_directional_score"])

        self.assertAlmostEqual(home, -away, places=12)
        self.assertAlmostEqual(
            float(result["final_factor_score"]), 2.0 * home, places=12
        )

    def test_identical_uniform_heatmaps_reduce_to_twice_mean_rating_gap(
        self,
    ) -> None:
        common_heatmap = [
            (50.0, 30.0),
            (52.5, 34.0),
            (55.0, 38.0),
            (50.0, 38.0),
        ]
        team_a_heatmaps = {
            player: list(common_heatmap) for player in ("a1", "a2", "a3")
        }
        team_b_heatmaps = {
            player: list(common_heatmap) for player in ("b1", "b2")
        }
        team_a_ratings = {"a1": 8.0, "a2": 7.0, "a3": 6.0}
        team_b_ratings = {"b1": 7.5, "b2": 5.5}

        result = FACTOR_ONE.matchup_advantage_factor(
            team_a_heatmaps,
            team_a_ratings,
            team_b_heatmaps,
            team_b_ratings,
            R=5.0,
            mode="sketch",
            aggregate="exposure",
        )
        expected = 2.0 * (
            statistics.fmean(team_a_ratings.values())
            - statistics.fmean(team_b_ratings.values())
        )
        self.assertAlmostEqual(result["final_factor_score"], expected, places=12)


@unittest.skipUnless(
    BACKTEST_PATH.exists(),
    f"offline backtest module not written yet: {BACKTEST_PATH}",
)
class PremierLeagueOfflinePipelineTests(unittest.TestCase):
    """Leakage and preprocessing contract for the new offline backtest."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.backtest = _load_module(
            BACKTEST_PATH, "_premier_league_factor_one_backtest_under_test"
        )

    def _callable(self, name: str) -> Callable[..., Any]:
        value = getattr(self.backtest, name, None)
        self.assertTrue(
            callable(value),
            msg=(
                f"{BACKTEST_PATH.name} must expose callable {name}() "
                "for offline regression testing"
            ),
        )
        return value

    def test_sofascore_coordinates_are_scaled_to_pitch_metres(self) -> None:
        convert = self._callable("sofascore_xy_to_metres")
        for source, expected in (
            ((0.0, 0.0), (0.0, 0.0)),
            ((50.0, 50.0), (52.5, 34.0)),
            ((100.0, 100.0), (105.0, 68.0)),
        ):
            actual = convert(*source)
            self.assertEqual(len(actual), 2)
            self.assertAlmostEqual(float(actual[0]), expected[0], places=12)
            self.assertAlmostEqual(float(actual[1]), expected[1], places=12)

    def test_equal_mass_conversion_is_fixed_length_deterministic_and_counted(
        self,
    ) -> None:
        convert = self._callable("sofascore_heatmap_to_equal_mass_points")
        compact = [
            {"x": 0.0, "y": 0.0, "count": 1},
            {"x": 100.0, "y": 100.0, "count": 3},
        ]
        repeated = [
            {"x": 0.0, "y": 0.0},
            {"x": 100.0, "y": 100.0},
            {"x": 100.0, "y": 100.0},
            {"x": 100.0, "y": 100.0},
        ]

        compact_points = convert(compact, point_count=8)
        repeated_points = convert(repeated, point_count=8)
        self.assertEqual(len(compact_points), 8)
        self.assertEqual(len(repeated_points), 8)
        self.assertEqual(compact_points, repeated_points)
        self.assertEqual(compact_points, convert(compact, point_count=8))
        self.assertEqual(compact_points.count((0.0, 0.0)), 2)
        self.assertEqual(compact_points.count((105.0, 68.0)), 6)

        # Raw touch volume must not change the Factor One point budget.
        high_volume = repeated * 100
        self.assertEqual(len(convert(high_volume, point_count=8)), 8)

    def test_matches_with_identical_kickoff_are_one_batch(self) -> None:
        group = self._callable("group_matches_by_kickoff")
        matches = [
            {"id": 4, "startTimestamp": 300},
            {"id": 2, "startTimestamp": 200},
            {"id": 1, "startTimestamp": 100},
            {"id": 3, "startTimestamp": 200},
        ]
        batches = list(group(matches))
        self.assertEqual(
            [[int(match["id"]) for match in batch] for batch in batches],
            [[1], [2, 3], [4]],
        )
        for batch in batches:
            self.assertEqual(
                len({int(match["startTimestamp"]) for match in batch}), 1
            )

    @staticmethod
    def _record(
        match_id: int,
        kickoff: int,
        home_rating: float,
        away_rating: float,
        *,
        home_heatmap: list[dict[str, float]] | None = None,
        away_heatmap: list[dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        common = [{"x": 50.0, "y": 50.0}] * 12
        return {
            "match_id": match_id,
            "start_timestamp": kickoff,
            "startTimestamp": kickoff,
            "home_team_id": 10,
            "away_team_id": 20,
            "home_score": 1,
            "away_score": 0,
            "players": [
                {
                    "player_id": 101,
                    "team_id": 10,
                    "starter": True,
                    "minutes": 90.0,
                    "rating": home_rating,
                    "heatmap": copy.deepcopy(home_heatmap or common),
                },
                {
                    "player_id": 201,
                    "team_id": 20,
                    "starter": True,
                    "minutes": 90.0,
                    "rating": away_rating,
                    "heatmap": copy.deepcopy(away_heatmap or common),
                },
            ],
        }

    @staticmethod
    def _rows_by_match(rows: Iterable[dict[str, Any]]) -> dict[int, dict[str, Any]]:
        return {int(row["match_id"]): row for row in rows}

    @staticmethod
    def _source_ids(row: dict[str, Any]) -> set[int]:
        raw = row.get("source_match_ids", [])
        if raw is None:
            return set()
        if isinstance(raw, str):
            return {int(value) for value in raw.split("|") if value}
        return {int(value) for value in raw}

    def test_walk_forward_cutoff_same_kickoff_and_target_input_canary(
        self,
    ) -> None:
        run = self._callable("run_walk_forward_records")
        records = [
            self._record(1, 100, 7.4, 6.2),
            # These deliberately duplicate teams/players at one kickoff.  It is
            # synthetic, but catches an implementation that appends match 2
            # before predicting match 3 in the same batch.
            self._record(2, 200, 8.5, 5.0),
            self._record(3, 200, 7.0, 6.5),
        ]
        mutated = copy.deepcopy(records)
        mutated[1]["players"][0]["rating"] = 1.0
        mutated[1]["players"][1]["rating"] = 10.0
        mutated[1]["players"][0]["heatmap"] = [{"x": 0.0, "y": 0.0}] * 80
        mutated[1]["players"][1]["heatmap"] = [
            {"x": 100.0, "y": 100.0}
        ] * 80

        kwargs = {
            "factor_func": FACTOR_ONE.matchup_advantage_factor,
            "heatmap_point_count": 12,
            "minimum_history_matches": 1,
        }
        original_rows = self._rows_by_match(run(copy.deepcopy(records), **kwargs))
        mutated_rows = self._rows_by_match(run(mutated, **kwargs))

        for match_id in (2, 3):
            self.assertIn(match_id, original_rows)
            self.assertIn(match_id, mutated_rows)
            self.assertAlmostEqual(
                float(original_rows[match_id]["factor_one_score"]),
                float(mutated_rows[match_id]["factor_one_score"]),
                places=12,
                msg=(
                    "Changing a target match's post-match rating/heatmap changed "
                    f"the prediction for match {match_id}; target or same-kickoff "
                    "data leaked across the prediction boundary"
                ),
            )

        for match_id in (2, 3):
            row = original_rows[match_id]
            source_ids = self._source_ids(row)
            self.assertNotIn(match_id, source_ids)
            self.assertTrue(source_ids.isdisjoint({2, 3}))
            self.assertTrue(
                float(row["max_source_timestamp"])
                < float(row.get("start_timestamp", row.get("startTimestamp", 200))),
                msg="Every source observation must be strictly before kickoff",
            )


if __name__ == "__main__":
    unittest.main()
