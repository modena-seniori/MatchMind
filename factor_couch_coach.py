import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def calculate_static_coach_factor(df: pd.DataFrame) -> pd.DataFrame:
    """
    输入: df 必须包含 ['manager_id', 'squad_value', 'points_earned']
    输出: 包含每个教练固定常数因子的 DataFrame
    """
    df_clean = df.dropna(subset=["squad_value", "points_earned"]).copy()
    df_clean["log_squad_value"] = np.log1p(df_clean["squad_value"])

    X = df_clean[["log_squad_value"]].values
    y = df_clean["points_earned"].values

    model = LinearRegression()
    model.fit(X, y)

    df_clean["expected_points"] = model.predict(X)
    df_clean["points_added"] = df_clean["points_earned"] - df_clean["expected_points"]

    coach_stats = df_clean.groupby("manager_id").agg(
        Coach_Alpha=("points_added", "mean"),
        Matches_Managed=("manager_id", "count"),
    ).reset_index()
    coach_stats.loc[coach_stats["Matches_Managed"] < 20, "Coach_Alpha"] = 0.0

    return coach_stats[["manager_id", "Coach_Alpha"]]

