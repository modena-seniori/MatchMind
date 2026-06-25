
import numpy as np
cd


def calculate_static_coach_factor(df):
    """
    输入: df 必须包含 ['manager_id', 'squad_value', 'points_earned']
    输出: 一个包含每个教练固定常数因子的 DataFrame
    """
    df_clean = df.dropna(subset=['squad_value', 'points_earned']).copy()

    # 1. 对身价取对数，因为身价和胜率往往是对数正态/边际递减关系
    df_clean['log_squad_value'] = np.log1p(df_clean['squad_value'])

    # 2. 拟合全样本基准线 (Baseline)
    X = df_clean[['log_squad_value']].values
    y = df_clean['points_earned'].values

    model = LinearRegression()
    model.fit(X, y)

    # 计算每场比赛基于牌面实力的“期望积分”
    df_clean['expected_points'] = model.predict(X)

    # 3. 计算单场超额收益 (Alpha)
    df_clean['points_added'] = df_clean['points_earned'] - df_clean['expected_points']

    # 4. 按教练进行分组求均值，得到唯一常数
    # 为了避免样本太少导致的极端值，可以过滤掉执教场次过少的教练
    coach_stats = df_clean.groupby('manager_id').agg(
        Coach_Alpha=('points_added', 'mean'),
        Matches_Managed=('manager_id', 'count')
    ).reset_index()

    # 设定阈值：例如至少执教过 20 场比赛才给予有效常数，否则置为 0 (均值)
    coach_stats.loc[coach_stats['Matches_Managed'] < 20, 'Coach_Alpha'] = 0.0

    return coach_stats[['manager_id', 'Coach_Alpha']]

# ==========================================
# 在主流程中的使用方式：
# ==========================================
# 1. 训练全量样本，提取出静态字典映射
# coach_constants_df = calculate_static_coach_factor(historical_matches)
#
# 2. 将这个常数作为静态字典 (Dict)，Merge 进你的分类模型特征表里
# classification_df = classification_df.merge(coach_constants_df, on='manager_id', how='left')
# classification_df['Coach_Alpha'] = classification_df['Coach_Alpha'].fillna(0.0)




def build_player_spatial_features(df, player_col='player_id', x_col='x_coord', y_col='y_coord',
                                  pitch_length=100.0, pitch_width=100.0,
                                  x_bins=20, y_bins=10):
    """
    将原始坐标数据映射到 10x20 的网格中，并计算每个球员在各区域的活动频率百分比。

    参数:
    df: 包含原始数据的 DataFrame
    player_col: 球员 ID 列名
    x_col/y_col: X 和 Y 坐标列名
    pitch_length/pitch_width: 球场的最大坐标系尺寸 (Opta通常是 100x100, StatsBomb 是 120x80)
    x_bins/y_bins: X轴和Y轴的划分网格数

    返回:
    特征矩阵 (DataFrame)，每行是一个球员，列是各个网格区域的活动百分比。
    """
    df_grid = df.copy()

    # 1. 向量化计算网格索引 (Binning)
    # 使用 np.clip 确保在球场边界线上的极值不会超出网格索引范围
    df_grid['x_bin'] = (df_grid[x_col] / (pitch_length / x_bins)).astype(int)
    df_grid['x_bin'] = np.clip(df_grid['x_bin'], 0, x_bins - 1)

    df_grid['y_bin'] = (df_grid[y_col] / (pitch_width / y_bins)).astype(int)
    df_grid['y_bin'] = np.clip(df_grid['y_bin'], 0, y_bins - 1)

    # 2. 生成唯一的区域 ID (Zone ID)
    # 例如: x=5, y=3，则 zone_id = 5 * 10 + 3 = 53
    df_grid['zone_id'] = df_grid['x_bin'] * y_bins + df_grid['y_bin']

    # 3. 统计每个球员在各个区域的活动次数 (聚合统计)
    # 使用 crosstab 进行极速的交叉表计数
    zone_counts = pd.crosstab(df_grid[player_col], df_grid['zone_id'])

    # 4. 补全缺失的区域列
    # 比赛中可能有些极端网格(如死角)没有任何人去过，需确保特征列固定为 200 列
    all_zones = range(x_bins * y_bins)
    missing_zones = [z for z in all_zones if z not in zone_counts.columns]

    # 批量添加缺失列并填充 0
    if missing_zones:
        missing_df = pd.DataFrame(0, index=zone_counts.index, columns=missing_zones)
        zone_counts = pd.concat([zone_counts, missing_df], axis=1)

    # 确保列名按 zone_0 到 zone_199 排序，并添加前缀
    zone_counts = zone_counts[sorted(all_zones)]
    zone_counts.columns = [f'zone_{col}' for col in zone_counts.columns]

    # 5. L1 归一化：将绝对次数转化为百分比 (消除上场时间不同带来的偏差)
    # 每行除以该行的总和
    zone_percentages = zone_counts.div(zone_counts.sum(axis=1), axis=0)

    return zone_percentages.fillna(0.0)


def build_team_spatial_dominance(df, x_bins=20, y_bins=10, pitch_length=100.0, pitch_width=100.0):
    """
    计算球队在 10x20 网格中的整体进攻与防守叠加强度。
    假设 df 中含有 'team_id' 和 'action_type' 列。
    """
    df_grid = df.copy()

    # 1. 定义攻防事件字典 (根据你的实际数据源供应商调整)
    defensive_actions = ['Tackle', 'Interception', 'Clearance', 'Block', 'Foul']
    offensive_actions = ['Pass', 'Dribble', 'Shot', 'Cross', 'KeyPass']

    # 标注阶段
    df_grid['phase'] = 'Other'
    df_grid.loc[df_grid['action_type'].isin(defensive_actions), 'phase'] = 'Defense'
    df_grid.loc[df_grid['action_type'].isin(offensive_actions), 'phase'] = 'Offense'

    # 过滤掉无关事件 (如换人、暂停等)
    df_grid = df_grid[df_grid['phase'].isin(['Defense', 'Offense'])]

    # 2. 向量化计算网格索引
    df_grid['x_bin'] = np.clip((df_grid['x_coord'] / (pitch_length / x_bins)).astype(int), 0, x_bins - 1)
    df_grid['y_bin'] = np.clip((df_grid['y_coord'] / (pitch_width / y_bins)).astype(int), 0, y_bins - 1)
    df_grid['zone_id'] = df_grid['x_bin'] * y_bins + df_grid['y_bin']

    # 3. 按照 [比赛, 球队, 攻防阶段, 网格区域] 进行多维度叠加计数
    # size() 会算出在每个格子里发生的动作总数
    zone_counts = df_grid.groupby(['match_id', 'team_id', 'phase', 'zone_id']).size().unstack(fill_value=0)

    # 4. 补全缺失网格 (确保永远是 200 列)
    all_zones = range(x_bins * y_bins)
    missing_zones = [z for z in all_zones if z not in zone_counts.columns]
    if missing_zones:
        missing_df = pd.DataFrame(0, index=zone_counts.index, columns=missing_zones)
        zone_counts = pd.concat([zone_counts, missing_df], axis=1)

    zone_counts = zone_counts[sorted(all_zones)]

    # 5. L1 归一化：计算空间控制的百分比分布
    team_spatial_pct = zone_counts.div(zone_counts.sum(axis=1), axis=0)

    # 6. 重塑格式，将 Defense 和 Offense 变成独立的列
    # 列名将变成: Def_zone_0, Def_zone_1..., Off_zone_0, Off_zone_1...
    team_features = team_spatial_pct.unstack(level='phase')
    team_features.columns = [f"{phase[:3]}_zone_{zone}" for phase, zone in team_features.columns]

    return team_features.fillna(0.0).reset_index()

# ==========================================
# 输出结果长相预览：
# match_id | team_id | Def_zone_0 | ... | Def_zone_199 | Off_zone_0 | ... | Off_zone_199
# 8654     | Team_A  | 0.05       | ... | 0.00         | 0.01       | ... | 0.02
# 8654     | Team_B  | 0.01       | ... | 0.08         | 0.04       | ... | 0.00
# ==========================================

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge


def generate_danger_weights(x_bins=20, y_bins=10):
    """
    生成一个 200 维的区域危险权重向量。
    越靠近 x_bins 的右侧（对方球门），且靠近 y_bins 的中轴线，权重越高。
    """
    weights = np.zeros(x_bins * y_bins)

    for x in range(x_bins):
        for y in range(y_bins):
            # 距离对方底线的距离 (越小越危险)
            dist_to_goal_line = x_bins - 1 - x
            # 距离中轴线的距离 (越小越危险)
            dist_to_center = abs(y - (y_bins / 2))

            # 简单的非线性危险系数衰减公式
            danger_score = np.exp(-0.3 * dist_to_goal_line) * np.exp(-0.2 * dist_to_center)

            zone_id = x * y_bins + y
            weights[zone_id] = danger_score

    return weights / np.max(weights)  # 归一化到 0~1


def calculate_match_expected_goals(df_schedule, df_team_spatial, danger_weights):
    """
    计算每场比赛双方的空间预期进球因子。

    df_schedule: 赛程表，必须包含 ['match_id', 'home_team', 'away_team', 'home_xG_actual', 'away_xG_actual']
    df_team_spatial: 上一步算出的球队空间特征表，包含 ['team_id', 'Off_zone_0'... 'Def_zone_199']
    """
    # 提取区域列名
    off_cols = [col for col in df_team_spatial.columns if col.startswith('Off_')]
    def_cols = [col for col in df_team_spatial.columns if col.startswith('Def_')]

    # 1. 将主队和客队的空间数据合并到赛程表中
    # 合并主队数据
    df = df_schedule.merge(df_team_spatial, left_on='home_team', right_on='team_id', how='left')
    df = df.rename(columns={col: f'home_{col}' for col in off_cols + def_cols})

    # 合并客队数据
    df = df.merge(df_team_spatial, left_on='away_team', right_on='team_id', how='left')
    df = df.rename(columns={col: f'away_{col}' for col in off_cols + def_cols})

    # 2. 计算空间错位指数 (Spatial Threat Index)
    home_sti = []
    away_sti = []

    for idx, row in df.iterrows():
        # 主队进攻 vs 客队防守
        home_off_vec = row[[f'home_{c}' for c in off_cols]].values
        away_def_vec = row[[f'away_{c}' for c in def_cols]].values

        # 错位计算：进攻减去防守，且只取大于0的部分 (打穿的部分)
        home_mismatch = np.maximum(0, home_off_vec - away_def_vec)
        # 乘以危险权重
        h_sti = np.dot(home_mismatch, danger_weights)
        home_sti.append(h_sti)

        # 客队进攻 vs 主队防守
        away_off_vec = row[[f'away_{c}' for c in off_cols]].values
        home_def_vec = row[[f'home_{c}' for c in def_cols]].values

        away_mismatch = np.maximum(0, away_off_vec - home_def_vec)
        a_sti = np.dot(away_mismatch, danger_weights)
        away_sti.append(a_sti)

    df['home_spatial_threat'] = home_sti
    df['away_spatial_threat'] = away_sti

    return df


def fit_xg_model(df_matches_with_threat):
    """
    通过岭回归，将空间压迫指数映射为最终的 xG 因子
    """
    # 这里我们用历史真实打出的 xG (home_xG_actual) 作为拟合目标
    # 在实盘中，记得使用扩展窗口 (Expanding Window) 防止数据穿越

    X_train = df_matches_with_threat[['home_spatial_threat', 'away_spatial_threat']].values

    # 拟合主队 xG
    y_home = df_matches_with_threat['home_xG_actual'].values
    ridge_home = Ridge(alpha=1.0)
    ridge_home.fit(X_train, y_home)
    df_matches_with_threat['Proj_Home_xG'] = ridge_home.predict(X_train)

    # 拟合客队 xG
    y_away = df_matches_with_threat['away_xG_actual'].values
    ridge_away = Ridge(alpha=1.0)
    ridge_away.fit(X_train, y_away)
    df_matches_with_threat['Proj_Away_xG'] = ridge_away.predict(X_train)

    return df_matches_with_threat[['match_id', 'Proj_Home_xG', 'Proj_Away_xG']]

# ==========================================
# 执行管线示例
# ==========================================
# 1. 获取 200 维危险权重矩阵
# danger_W = generate_danger_weights()

# 2. 计算出每场比赛双方的空间错位指数
# df_matched = calculate_match_expected_goals(schedule_df, team_spatial_df, danger_W)

# 3. 将指数转化为可用的特征因子 (Proj_Home_xG, Proj_Away_xG)
# final_xg_factors = fit_xg_model(df_matched)