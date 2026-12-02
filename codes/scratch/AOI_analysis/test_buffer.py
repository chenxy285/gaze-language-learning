import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches
import os
import glob
import re

# ==========================================
# 1. 核心配置
# ==========================================
BUFFER_S = 1.0

# 你的 GESTURE_TIMESTAMPS 字典保持不变...
GESTURE_TIMESTAMPS = {
    'stad': {
        'complex': {
            'Smusi': [(48.0, 50.0), (81.0, 83.0), (370.0, 373.0)],
            'Naja': [(148.0, 150.0), (234.0, 236.0), (246.0, 248.0)],
            'Jota': [(177.0, 179.0), (184.0, 186.0), (228.0, 230.0)]
        },
        'simpel': {
            'Smusi': [(48.0, 50.0), (81.0, 83.0), (370.0, 373.0)],
            'Naja': [(148.0, 150.0), (234.0, 236.0), (246.0, 248.0)],
            'Jota': [(177.0, 179.0), (184.0, 186.0), (228.0, 230.0)]
        }
    },
    'kasteel': {
        'complex': {
            'Viro': [(11.0, 13.0), (14.0, 16.0), (426.0, 429.0)],
            'Bowo': [(178.0, 181.0), (215.0, 217.0), (259.0, 262.0)],
            'Klufy': [(204.0, 208.0), (225.0, 227.0), (286.0, 288.0)]
        },
        'simpel': {
            'Viro': [(11.0, 13.0), (14.0, 16.0), (426.0, 429.0)],
            'Bowo': [(178.0, 181.0), (214.0, 217.0), (259.0, 262.0)],
            'Klufy': [(204.0, 207.0), (224.0, 227.0), (286.0, 288.0)]
        }
    },
    'piraat': {
        'complex': {
            'Wefu': [(36.0, 40.0), (149.0, 151.0), (190.0, 193.0)],
            'Bripa': [(49.0, 52.0), (176.0, 179.0), (321.0, 323.0)],
            'Nopo': [(89.0, 92.0), (366.0, 369.0), (400.0, 403.0)]
        },
        'simpel': {
            'Wefu': [(34.0, 37.0), (146.0, 148.0), (187.0, 189.0)],
            'Bripa': [(46.0, 48.0), (174.0, 176.0), (319.0, 321.0)],
            'Nopo': [(87.0, 90.0), (364.0, 365.0), (397.0, 399.0)]
        }
    }
}

MAPPING_FILE = f'/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/AOI_analysis/mapping/fix_aoi_mapping_buffer_{BUFFER_S}.csv'
GROUPS_DIR = f'/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/data_analysis/recallability_groups/'
OUTPUT_DIR = f'/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/AOI_analysis/visual/aoi_map_by_group'
# 这里需要你之前 parquet 文件的路径来提取 Video_Start_TS
RAW_DATA_PATH = '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/recordings_with_scores.parquet'

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. 辅助函数：计算绝对理论窗口
# ==========================================
def get_theoretical_timing(row):
    """返回 (理论绝对起点_us, 理论总时长_us)"""
    story = row['Story'].lower()
    cond = 'complex' if 'complex' in row['Condition'].lower() else 'simpel'
    word = row['Word'].capitalize()
    occ_idx = int(row['Occurrence']) - 1
    v_start = row['Video_Start_TS']

    try:
        rel_start, rel_end = GESTURE_TIMESTAMPS[story][cond][word][occ_idx]
        abs_start_us = v_start + (rel_start - BUFFER_S) * 1_000_000
        duration_us = (rel_end - rel_start + 2 * BUFFER_S) * 1_000_000
        return pd.Series([abs_start_us, duration_us])
    except:
        return pd.Series([np.nan, np.nan])


def plot_aoi_proportion_normalized(group_file_path, df_mapping, df_vstart):
    file_name_raw = os.path.basename(group_file_path)
    if 'group_by_' not in file_name_raw: return

    # 数据加载与合并
    df_group = pd.read_csv(group_file_path)[['File_name', 'recallability_group']]

    def clean_id(s):
        return str(s).replace('.parquet', '').replace('_cleaned', '').strip().lower()

    df_group['File_name'] = df_group['File_name'].apply(clean_id)

    df_feat = df_mapping.copy()
    df_feat['File_name'] = df_feat['File_name'].apply(clean_id)

    # 合并分组信息
    df_plot = pd.merge(df_feat, df_group, on='File_name', how='inner')
    # 合并 Video_Start_TS 信息
    df_plot = pd.merge(df_plot, df_vstart, on='File_name', how='left')

    if df_plot['Video_Start_TS'].isnull().any():
        print(f"⚠️ 警告: 部分文件缺失 Video_Start_TS")

    # 计算理论时间轴
    timing_info = df_plot.apply(get_theoretical_timing, axis=1)
    df_plot[['Abs_Theory_Start', 'Theory_Duration']] = timing_info

    # 归一化百分比
    df_plot['Time_Pct'] = (df_plot['Timestamp'] - df_plot['Abs_Theory_Start']) / df_plot['Theory_Duration']

    # 严格过滤 (0-1 范围外的数据不属于该窗口)
    df_plot = df_plot[(df_plot['Time_Pct'] >= 0) & (df_plot['Time_Pct'] <= 1)].copy()

    if df_plot.empty: return

    # 分箱与统计
    bin_res = 0.01
    df_plot['Pct_Bin'] = (df_plot['Time_Pct'] // bin_res) * bin_res
    prop_df = df_plot.groupby(['recallability_group', 'Pct_Bin', 'HAAR_Target_Group']).size().reset_index(name='count')
    total_counts = prop_df.groupby(['recallability_group', 'Pct_Bin'])['count'].transform('sum')
    prop_df['Proportion'] = prop_df['count'] / total_counts


    # 绘图逻辑 (对称 Buffer 标注)
    custom_palette = {'Primary Target': '#E74C3C', 'Secondary Target': '#F39C12', 'Off-target': '#BDC3C7'}
    hue_order = ['Primary Target', 'Secondary Target', 'Off-target']
    fig, axes = plt.subplots(1, 2, figsize=(22, 9), sharey=True)
    groups = ['high', 'low']

    for i, group in enumerate(groups):

        # --- ⭐ 插入诊断逻辑：放在循环内部，这样 'group' 变量就存在了 ---
        group_raw_data = df_plot[df_plot['recallability_group'] == group]
        total_recs = group_raw_data['File_name'].nunique()
        n_check = group_raw_data.groupby('Pct_Bin')['File_name'].nunique()

        print(f"\n[诊断 - {file_name_raw}] Group: {group.upper()}")
        print(f"  - 参与总 Recording 数: {total_recs}")
        print(f"  - 0% 进度时的样本量: {n_check.get(0.0, 0)}")
        print(f"  - 50% 进度时的样本量: {n_check.get(0.5, 0)}")
        print(f"  - 99% 进度时的样本量: {n_check.get(0.99, 0)}")
        # --------------------------------------------------------

        subset = prop_df[prop_df['recallability_group'] == group]
        if subset.empty: continue
        pivot_df = subset.pivot(index='Pct_Bin', columns='HAAR_Target_Group', values='Proportion').fillna(0)
        for col in hue_order:
            if col not in pivot_df.columns: pivot_df[col] = 0
        pivot_df = pivot_df[hue_order]

        # 计算该组平均 Buffer 占比
        avg_dur = df_plot[df_plot['recallability_group'] == group]['Theory_Duration'].mean()
        buffer_pct = (BUFFER_S * 1_000_000 / avg_dur) * 100

        axes[i].stackplot(pivot_df.index * 100, pivot_df.T, labels=hue_order,
                          colors=[custom_palette[c] for c in hue_order], alpha=0.8)

        # 绘制 Buffer 阴影
        for p, label in zip([buffer_pct, 100 - buffer_pct], ["PRE-BUFFER", "POST-BUFFER"]):
            axes[i].axvspan(0 if "PRE" in label else p, p if "PRE" in label else 100, color='#2C3E50', alpha=0.15)
            axes[i].axvline(x=p, color='black', linestyle='--', linewidth=1)
            axes[i].text(p / 2 if "PRE" in label else p + (100 - p) / 2, 1.02, label, ha='center', fontweight='bold')

        axes[i].set_xlim(0, 100)
        axes[i].set_ylim(0, 1.05)
        axes[i].set_title(f"Group: {group.upper()}")

    plt.suptitle(f"Theoretically Aligned Proportion Flow (Absolute Sync)\nFile: {file_name_raw}", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 0.88, 0.95])

    save_path = os.path.join(OUTPUT_DIR, file_name_raw.replace('.csv', '_absolute_aligned.png'))
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ 已生成绝对对齐图表: {save_path}")


def plot_absolute_attendance_stack(group_file_path, df_mapping, df_vstart):
    file_name_raw = os.path.basename(group_file_path)
    if 'group_by_' not in file_name_raw: return

    # 数据加载与清洗
    df_group = pd.read_csv(group_file_path)[['File_name', 'recallability_group']]

    def clean_id(s):
        return str(s).replace('.parquet', '').replace('_cleaned', '').strip().lower()

    df_group['File_name'] = df_group['File_name'].apply(clean_id)
    df_feat = df_mapping.copy()
    df_feat['File_name'] = df_feat['File_name'].apply(clean_id)

    # 合并数据
    df_plot = pd.merge(df_feat, df_group, on='File_name', how='inner')
    df_plot = pd.merge(df_plot, df_vstart, on='File_name', how='left')

    # 计算理论百分比
    timing_info = df_plot.apply(get_theoretical_timing, axis=1)
    df_plot[['Abs_Theory_Start', 'Theory_Duration']] = timing_info
    df_plot['Time_Pct'] = (df_plot['Timestamp'] - df_plot['Abs_Theory_Start']) / df_plot['Theory_Duration']
    df_plot = df_plot[(df_plot['Time_Pct'] >= 0) & (df_plot['Time_Pct'] <= 1)].copy()

    # ⭐ 计算每组的总 Recording 数量 (作为固定分母)
    group_totals = df_plot.groupby('recallability_group')['File_name'].nunique().to_dict()

    # 分箱
    bin_res = 0.01
    df_plot['Pct_Bin'] = (df_plot['Time_Pct'] // bin_res) * bin_res

    # 统计 count
    prop_df = df_plot.groupby(['recallability_group', 'Pct_Bin', 'HAAR_Target_Group']).size().reset_index(name='count')

    # ⭐ 核心逻辑修改：分母设为该组总 Recording 数，而非当前 Bin 的 count
    prop_df['Attendance'] = prop_df.apply(lambda x: x['count'] / group_totals[x['recallability_group']], axis=1)

    # 绘图
    custom_palette = {'Primary Target': '#E74C3C', 'Secondary Target': '#F39C12', 'Off-target': '#BDC3C7'}
    hue_order = ['Primary Target', 'Secondary Target', 'Off-target']
    fig, axes = plt.subplots(1, 2, figsize=(22, 9), sharey=True)
    groups = ['high', 'low']

    for i, group in enumerate(groups):
        subset = prop_df[prop_df['recallability_group'] == group]
        if subset.empty: continue

        pivot_df = subset.pivot(index='Pct_Bin', columns='HAAR_Target_Group', values='Attendance').fillna(0)
        for col in hue_order:
            if col not in pivot_df.columns: pivot_df[col] = 0
        pivot_df = pivot_df[hue_order]

        # 计算平均 Buffer 占比
        avg_dur = df_plot[df_plot['recallability_group'] == group]['Theory_Duration'].mean()
        buffer_pct = (BUFFER_S * 1_000_000 / avg_dur) * 100

        # 绘制堆叠面积图 (此时总高度代表该时刻的整体注视率)
        axes[i].stackplot(pivot_df.index * 100, pivot_df.T, labels=hue_order,
                          colors=[custom_palette[c] for c in hue_order], alpha=0.8)

        # Buffer 阴影
        for p, label in zip([buffer_pct, 100 - buffer_pct], ["PRE-BUFFER", "POST-BUFFER"]):
            axes[i].axvspan(0 if "PRE" in label else p, p if "PRE" in label else 100, color='#2C3E50', alpha=0.15)
            axes[i].axvline(x=p, color='black', linestyle='--', linewidth=1)

        axes[i].set_xlim(0, 100)
        axes[i].set_ylim(0, 1.05)  # 高度最大为 1.0 (100% 参与)
        axes[i].set_title(f"Group: {group.upper()} (N={group_totals[group]})", fontsize=15)
        axes[i].set_ylabel("Fixation Probability (Attendance)")

    plt.suptitle(f"Absolute Gaze Attendance Flow\nFile: {file_name_raw}", fontsize=18, y=0.98)
    plt.tight_layout(rect=[0, 0.03, 0.88, 0.92])

    save_path = os.path.join(OUTPUT_DIR, file_name_raw.replace('.csv', '_absolute_attendance.png'))
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ 已生成绝对参与度图表: {save_path}")


def main():
    # 1. 预先提取 Video_Start_TS 映射表
    df_raw = pd.read_parquet(RAW_DATA_PATH, columns=['File_name', 'Video_Start_TS'])

    def clean_id(s): return str(s).replace('.parquet', '').replace('_cleaned', '').strip().lower()

    df_raw['File_name'] = df_raw['File_name'].apply(clean_id)
    df_vstart = df_raw.drop_duplicates('File_name')

    # 2. 执行绘图
    df_mapping = pd.read_csv(MAPPING_FILE)
    group_files = glob.glob(os.path.join(GROUPS_DIR, "group_by_*.csv"))
    for g_file in group_files:
        plot_aoi_proportion_normalized(g_file, df_mapping, df_vstart)
        plot_absolute_attendance_stack(g_file, df_mapping, df_vstart)


if __name__ == "__main__":
    main()