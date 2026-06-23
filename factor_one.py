import numpy as np
from typing import Dict, List, Tuple, Optional, Any


Point = Tuple[float, float]
Heatmaps = Dict[str, List[Point]]
Ratings = Dict[str, float]


def overlap_intensity(d, R: float = 5.0, mode: str = "sketch"):
    """
    计算两个热区点之间的重合强度 I(d)。

    Parameters
    ----------
    d:
        两个点之间的距离，可以是 float，也可以是 numpy array。
    R:
        对位半径，默认 5 米。
    mode:
        "sketch": 使用你图里的近似公式：
            I = 1/2 * (2R - d) * sqrt(R^2 - (d/2)^2)

        "diamond": 如果严格按完整棱形面积近似：
            I = (2R - d) * sqrt(R^2 - (d/2)^2)

        "lens": 使用两个圆真实重叠面积公式：
            I = 2R^2 arccos(d/2R) - d/2 * sqrt(4R^2 - d^2)

    Returns
    -------
    overlap intensity
    """

    d_arr = np.asarray(d, dtype=float)
    result = np.zeros_like(d_arr, dtype=float)

    mask = (d_arr >= 0) & (d_arr < 2 * R)
    valid_d = d_arr[mask]

    if mode == "sketch":
        result[mask] = 0.5 * (2 * R - valid_d) * np.sqrt(
            np.maximum(R**2 - (valid_d / 2) ** 2, 0)
        )

    elif mode == "diamond":
        result[mask] = (2 * R - valid_d) * np.sqrt(
            np.maximum(R**2 - (valid_d / 2) ** 2, 0)
        )

    elif mode == "lens":
        result[mask] = (
            2 * R**2 * np.arccos(valid_d / (2 * R))
            - 0.5 * valid_d * np.sqrt(np.maximum(4 * R**2 - valid_d**2, 0))
        )

    else:
        raise ValueError("mode must be one of: 'sketch', 'diamond', 'lens'")

    if np.isscalar(d):
        return float(result)

    return result


def _to_array(points: List[Point]) -> np.ndarray:
    """
    把热区点转成 numpy array，并检查格式。
    """
    arr = np.asarray(points, dtype=float)

    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("Each player's heatmap must be a list of (x, y) points.")

    return arr


def raw_overlap_between_two_players(
    heatmap_1: List[Point],
    heatmap_2: List[Point],
    R: float = 5.0,
    mode: str = "sketch",
) -> float:
    """
    计算两个球员之间的原始热区重合强度。
    """

    points_1 = _to_array(heatmap_1)
    points_2 = _to_array(heatmap_2)

    if len(points_1) == 0 or len(points_2) == 0:
        return 0.0

    # distances shape: len(points_1) x len(points_2)
    distances = np.linalg.norm(
        points_1[:, None, :] - points_2[None, :, :],
        axis=2
    )

    intensities = overlap_intensity(distances, R=R, mode=mode)

    return float(np.sum(intensities))


def directional_weight_matrix(
    focal_heatmaps: Heatmaps,
    opponent_heatmaps: Heatmaps,
    R: float = 5.0,
    mode: str = "sketch",
) -> Dict[str, Any]:
    """
    计算“从 focal team 视角看 opponent team”的对位权重矩阵。

    例如：
    A1 -> B1, B2, B3 ...
    A2 -> B1, B2, B3 ...

    注意：
    A1 对 B1 的权重，不一定等于 B1 对 A1 的权重。
    因为这里是按每个 focal player 的 row sum 来 normalize。
    """

    focal_players = list(focal_heatmaps.keys())
    opponent_players = list(opponent_heatmaps.keys())

    raw_matrix = np.zeros((len(focal_players), len(opponent_players)))

    for i, focal_player in enumerate(focal_players):
        for j, opponent_player in enumerate(opponent_players):
            raw_matrix[i, j] = raw_overlap_between_two_players(
                focal_heatmaps[focal_player],
                opponent_heatmaps[opponent_player],
                R=R,
                mode=mode,
            )

    row_sums = raw_matrix.sum(axis=1, keepdims=True)

    weight_matrix = np.divide(
        raw_matrix,
        row_sums,
        out=np.zeros_like(raw_matrix),
        where=row_sums > 1e-12
    )

    return {
        "focal_players": focal_players,
        "opponent_players": opponent_players,
        "raw_matrix": raw_matrix,
        "weight_matrix": weight_matrix,
        "row_sums": row_sums.flatten(),
    }


def directional_matchup_score(
    focal_heatmaps: Heatmaps,
    focal_ratings: Ratings,
    opponent_heatmaps: Heatmaps,
    opponent_ratings: Ratings,
    R: float = 5.0,
    mode: str = "sketch",
    aggregate: str = "exposure",
) -> Dict[str, Any]:
    """
    计算某一队从自己视角出发的对位优势。

    对每个 focal player i：

        opponent_weighted_rating_i
        = sum_j weight_{i,j} * opponent_rating_j

        player_advantage_i
        = focal_rating_i - opponent_weighted_rating_i

    然后把所有球员的 player_advantage 聚合成一个 team directional score。

    aggregate:
        "exposure":
            按每个球员的热区重合总量加权。
            哪些球员实际发生更多空间对位，就更重要。

        "mean":
            所有发生对位的球员等权平均。

        "sum":
            直接加总，不太推荐，因为会受球员数量影响。
    """

    matrix_info = directional_weight_matrix(
        focal_heatmaps,
        opponent_heatmaps,
        R=R,
        mode=mode,
    )

    focal_players = matrix_info["focal_players"]
    opponent_players = matrix_info["opponent_players"]
    W = matrix_info["weight_matrix"]
    exposure = matrix_info["row_sums"]

    focal_rating_array = np.array([focal_ratings[p] for p in focal_players])
    opponent_rating_array = np.array([opponent_ratings[p] for p in opponent_players])

    opponent_weighted_rating = W @ opponent_rating_array

    active = exposure > 1e-12

    player_advantage = np.zeros(len(focal_players))
    player_advantage[active] = (
        focal_rating_array[active] - opponent_weighted_rating[active]
    )

    if aggregate == "exposure":
        if exposure.sum() <= 1e-12:
            score = 0.0
        else:
            score = float(np.dot(exposure, player_advantage) / exposure.sum())

    elif aggregate == "mean":
        if active.sum() == 0:
            score = 0.0
        else:
            score = float(np.mean(player_advantage[active]))

    elif aggregate == "sum":
        score = float(np.sum(player_advantage))

    else:
        raise ValueError("aggregate must be one of: 'exposure', 'mean', 'sum'")

    player_details = {}

    for i, player in enumerate(focal_players):
        player_details[player] = {
            "rating": float(focal_rating_array[i]),
            "weighted_opponent_rating": float(opponent_weighted_rating[i]),
            "player_advantage": float(player_advantage[i]),
            "exposure": float(exposure[i]),
            "opponent_weights": {
                opponent_players[j]: float(W[i, j])
                for j in range(len(opponent_players))
            }
        }

    return {
        "directional_score": score,
        "player_details": player_details,
        "matrix_info": matrix_info,
    }


def matchup_advantage_factor(
    team_a_heatmaps: Heatmaps,
    team_a_ratings: Ratings,
    team_b_heatmaps: Heatmaps,
    team_b_ratings: Ratings,
    R: float = 5.0,
    mode: str = "sketch",
    aggregate: str = "exposure",
) -> Dict[str, Any]:
    """
    最终对位优势因子。

    team_a_directional_score:
        从 A 队球员视角看，A 相对 B 的评分优势。

    team_b_directional_score:
        从 B 队球员视角看，B 相对 A 的评分优势。

    final_factor_score:
        A 的最终对位优势 = A directional score - B directional score

    如果 final_factor_score > 0:
        对位优势偏向 A 队。

    如果 final_factor_score < 0:
        对位优势偏向 B 队。
    """

    a_result = directional_matchup_score(
        team_a_heatmaps,
        team_a_ratings,
        team_b_heatmaps,
        team_b_ratings,
        R=R,
        mode=mode,
        aggregate=aggregate,
    )

    b_result = directional_matchup_score(
        team_b_heatmaps,
        team_b_ratings,
        team_a_heatmaps,
        team_a_ratings,
        R=R,
        mode=mode,
        aggregate=aggregate,
    )

    final_score = (
        a_result["directional_score"]
        - b_result["directional_score"]
    )

    if final_score > 0:
        prediction = "Team A has matchup advantage"
    elif final_score < 0:
        prediction = "Team B has matchup advantage"
    else:
        prediction = "Neutral matchup advantage"

    return {
        "final_factor_score": float(final_score),
        "team_a_directional_score": float(a_result["directional_score"]),
        "team_b_directional_score": float(b_result["directional_score"]),
        "prediction": prediction,
        "team_a_details": a_result,
        "team_b_details": b_result,
    }
