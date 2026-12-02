import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd
import os
import glob
import re


def analyze_recallability_aoi_universal(group_file_path, df_aoi, feature_list):
    """
    AOI 分析（修正版）
    ✔ 正确 unit = recording（不是 window）
    """

    # ===============================
    # 1. 解析 group 文件
    # ===============================
    file_name_raw = os.path.basename(group_file_path)
    parts = file_name_raw.replace('group_by_', '').replace('.csv', '').split('_')

    if 'totale' in parts:
        analysis_level = 'total'
        difficulty = 'total'
        rule = parts[-1]
    else:
        analysis_level = 'word_level'
        difficulty = parts[1]
        rule = parts[-1]

    # ===============================
    # 2. 读取 group
    # ===============================
    df_recall = pd.read_csv(group_file_path)

    def clean_id(s):
        return str(s).replace('.parquet', '').replace('_cleaned', '').strip().lower()

    df_recall['File_name'] = df_recall['File_name'].apply(clean_id)

    # ===============================
    # 3. AOI 数据
    # ===============================
    df_feat = df_aoi.copy()
    df_feat['File_name'] = df_feat['File_name'].apply(clean_id)

    # ===============================
    # 4. difficulty 对齐
    # ===============================
    if analysis_level == 'word_level':
        difficulty_map = {
            'easy': ['Naja', 'Bowo', 'Nopo'],
            'medium': ['Jota', 'Viro', 'Wefu'],
            'hard': ['Smusi', 'Klufy', 'Bripa']
        }
        target_words = difficulty_map.get(difficulty.lower(), [])
        df_feat = df_feat[df_feat['Word'].isin(target_words)]

    # ===============================
    # 5. merge（window-level）
    # ===============================
    df_merged = pd.merge(
        df_recall[['File_name', 'recallability_group']],
        df_feat,
        on='File_name',
        how='inner'
    )

    # ===============================
    # ⭐ STEP 6：先按 recording 聚合（关键修复）
    # ===============================
    df_recording = df_merged.groupby(
        ['File_name', 'Story', 'Condition', 'recallability_group']
    )[feature_list].mean().reset_index()

    # ===============================
    # 7. 再按 group 汇总
    # ===============================
    group_cols = ['Story', 'Condition', 'recallability_group']

    agg_dict = {feat: ['mean', list] for feat in feature_list}

    df_summary = df_recording.groupby(group_cols).agg(agg_dict).reset_index()

    # ===============================
    # 8. flatten columns
    # ===============================
    new_cols = []
    for col in df_summary.columns:
        if col[0] in group_cols:
            new_cols.append(col[0])
        else:
            suffix = 'avg' if col[1] == 'mean' else 'raw'
            new_cols.append(f"{col[0]}_{suffix}")
    df_summary.columns = new_cols

    # ===============================
    # 9. metadata
    # ===============================
    df_summary['Difficulty_Type'] = difficulty
    df_summary['Split_Rule'] = rule

    # ⭐ n_samples（现在是 recording 数）
    counts = df_recording.groupby(group_cols).size().reset_index(name='n_samples')
    df_summary = pd.merge(df_summary, counts, on=group_cols)

    return df_summary


def main():
    # ===============================
    # 路径
    # ===============================
    group_folder = OUTPUTS_DIR + '/data_analysis/recallability_groups_idt/'
    output_base_folder = OUTPUTS_DIR + '/AOI_analysis/haar_by_group_idt/'

    os.makedirs(output_base_folder, exist_ok=True)

    # ===============================
    # AOI 文件（不同 buffer）
    # ===============================
    haar_files = glob.glob(
        OUTPUTS_DIR + '/AOI_analysis/haar_idt/haar_summary_*.csv'
    )

    group_files = glob.glob(os.path.join(group_folder, "group_by_*.csv"))

    target_features = [
        'Hand_Hit_Rate',
        'Hand_Dwell_Proportion',
        'Head_Hit_Rate',
        'Head_Dwell_Proportion',
        'Human_Hit_Rate',
        'Off_Target_Rate',
        'Avg_Hand_Fix_Duration',
        'Avg_Head_Fix_Duration'
    ]

    print("📢 开始 AOI 分组分析（已修复 unit）\n")

    for haar_path in haar_files:
        buffer_val = re.search(r'_(\d+\.\d+)\.csv', os.path.basename(haar_path)).group(1)

        print(f"\n🔔 Buffer = {buffer_val}")

        df_aoi = pd.read_csv(haar_path)

        buffer_output_folder = os.path.join(output_base_folder, f"buffer_{buffer_val}")
        os.makedirs(buffer_output_folder, exist_ok=True)

        for g_path in group_files:
            g_name = os.path.basename(g_path)

            print(f"  📊 {g_name}")

            df_res = analyze_recallability_aoi_universal(
                g_path,
                df_aoi,
                target_features
            )

            save_name = g_name.replace("group_by_", "compare_aoi_")
            df_res.to_csv(os.path.join(buffer_output_folder, save_name), index=False)

    print("\n✅ 所有 AOI 分析完成（unit = recording）")


if __name__ == '__main__':
    main()