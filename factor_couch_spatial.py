import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def build_player_spatial_features(
    df,
    player_col="player_id",
    x_col="x_coord",
    y_col="y_coord",
    pitch_length=100.0,
    pitch_width=100.0,
    x_bins=20,
    y_bins=10,
):
    df_grid = df.copy()
    df_grid["x_bin"] = (df_grid[x_col] / (pitch_length / x_bins)).astype(int)
    df_grid["x_bin"] = np.clip(df_grid["x_bin"], 0, x_bins - 1)
    df_grid["y_bin"] = (df_grid[y_col] / (pitch_width / y_bins)).astype(int)
    df_grid["y_bin"] = np.clip(df_grid["y_bin"], 0, y_bins - 1)
    df_grid["zone_id"] = df_grid["x_bin"] * y_bins + df_grid["y_bin"]

    zone_counts = pd.crosstab(df_grid[player_col], df_grid["zone_id"])
    all_zones = range(x_bins * y_bins)
    missing_zones = [z for z in all_zones if z not in zone_counts.columns]
    if missing_zones:
        missing_df = pd.DataFrame(0, index=zone_counts.index, columns=missing_zones)
        zone_counts = pd.concat([zone_counts, missing_df], axis=1)
    zone_counts = zone_counts[sorted(all_zones)]
    zone_counts.columns = [f"zone_{col}" for col in zone_counts.columns]
    zone_percentages = zone_counts.div(zone_counts.sum(axis=1), axis=0)
    return zone_percentages.fillna(0.0)


def build_team_spatial_dominance(df, x_bins=20, y_bins=10, pitch_length=100.0, pitch_width=100.0):
    df_grid = df.copy()
    defensive_actions = ["Tackle", "Interception", "Clearance", "Block", "Foul"]
    offensive_actions = ["Pass", "Dribble", "Shot", "Cross", "KeyPass", "Touch"]
    df_grid["phase"] = "Other"
    df_grid.loc[df_grid["action_type"].isin(defensive_actions), "phase"] = "Defense"
    df_grid.loc[df_grid["action_type"].isin(offensive_actions), "phase"] = "Offense"
    df_grid = df_grid[df_grid["phase"].isin(["Defense", "Offense"])]

    df_grid["x_bin"] = np.clip((df_grid["x_coord"] / (pitch_length / x_bins)).astype(int), 0, x_bins - 1)
    df_grid["y_bin"] = np.clip((df_grid["y_coord"] / (pitch_width / y_bins)).astype(int), 0, y_bins - 1)
    df_grid["zone_id"] = df_grid["x_bin"] * y_bins + df_grid["y_bin"]

    zone_counts = df_grid.groupby(["match_id", "team_id", "phase", "zone_id"]).size().unstack(fill_value=0)
    all_zones = range(x_bins * y_bins)
    missing_zones = [z for z in all_zones if z not in zone_counts.columns]
    if missing_zones:
        missing_df = pd.DataFrame(0, index=zone_counts.index, columns=missing_zones)
        zone_counts = pd.concat([zone_counts, missing_df], axis=1)
    zone_counts = zone_counts[sorted(all_zones)]
    team_spatial_pct = zone_counts.div(zone_counts.sum(axis=1), axis=0)
    team_features = team_spatial_pct.unstack(level="phase")
    # unstack yields (zone_id, phase) column tuples (names: ['zone_id', 'phase']).
    team_features.columns = [f"{phase[:3]}_zone_{zone}" for zone, phase in team_features.columns]
    return team_features.fillna(0.0).reset_index()


def generate_danger_weights(x_bins=20, y_bins=10):
    weights = np.zeros(x_bins * y_bins)
    for x in range(x_bins):
        for y in range(y_bins):
            dist_to_goal_line = x_bins - 1 - x
            dist_to_center = abs(y - (y_bins / 2))
            danger_score = np.exp(-0.3 * dist_to_goal_line) * np.exp(-0.2 * dist_to_center)
            weights[x * y_bins + y] = danger_score
    return weights / np.max(weights)


def calculate_match_expected_goals(df_schedule, df_team_spatial, danger_weights):
    off_cols = [col for col in df_team_spatial.columns if col.startswith("Off_")]
    def_cols = [col for col in df_team_spatial.columns if col.startswith("Def_")]
    df = df_schedule.merge(df_team_spatial, left_on="home_team", right_on="team_id", how="left")
    df = df.rename(columns={col: f"home_{col}" for col in off_cols + def_cols})
    df = df.merge(df_team_spatial, left_on="away_team", right_on="team_id", how="left")
    df = df.rename(columns={col: f"away_{col}" for col in off_cols + def_cols})

    home_sti = []
    away_sti = []
    for _, row in df.iterrows():
        home_off_vec = row[[f"home_{c}" for c in off_cols]].values
        away_def_vec = row[[f"away_{c}" for c in def_cols]].values
        home_sti.append(np.dot(np.maximum(0, home_off_vec - away_def_vec), danger_weights))

        away_off_vec = row[[f"away_{c}" for c in off_cols]].values
        home_def_vec = row[[f"home_{c}" for c in def_cols]].values
        away_sti.append(np.dot(np.maximum(0, away_off_vec - home_def_vec), danger_weights))

    df["home_spatial_threat"] = home_sti
    df["away_spatial_threat"] = away_sti
    return df


def fit_xg_model(df_matches_with_threat):
    X_train = df_matches_with_threat[["home_spatial_threat", "away_spatial_threat"]].values
    y_home = df_matches_with_threat["home_xG_actual"].values
    ridge_home = Ridge(alpha=1.0)
    ridge_home.fit(X_train, y_home)
    df_matches_with_threat["Proj_Home_xG"] = ridge_home.predict(X_train)

    y_away = df_matches_with_threat["away_xG_actual"].values
    ridge_away = Ridge(alpha=1.0)
    ridge_away.fit(X_train, y_away)
    df_matches_with_threat["Proj_Away_xG"] = ridge_away.predict(X_train)
    return df_matches_with_threat[["match_id", "Proj_Home_xG", "Proj_Away_xG"]]

