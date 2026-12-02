import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
import pandas as pd
import os
import glob
import re


# ==========================================
# 实验设计全集配置
# ==========================================
STORY_WORD_MAP = {
    'stad': ['Smusi', 'Naja', 'Jota'],
    'kasteel': ['Viro', 'Bowo', 'Klufy'],
    'piraat': ['Wefu', 'Bripa', 'Nopo']
}


def analyze_ccf_universal(group_file_path, df_ccf, feature_list):
    """
    Cross-correlation 分析
    ✔ unit = recording
    ✔ compare recallability groups
    """

    # ===============================
    # 1. 解析 group 文件
    # ===============================
    file_name_raw = os.path.basename(group_file_path)

    parts = (
        file_name_raw
        .replace('group_by_', '')
        .replace('.csv', '')
        .split('_')
    )

    if 'totale' in parts:
        analysis_level = 'total'
        difficulty = 'total'
        rule = parts[-1]

    else:
        analysis_level = 'word_level'
        difficulty = parts[1]
        rule = parts[-1]

    # ===============================
    # 2. 读取 recallability group
    # ===============================
    df_recall = pd.read_csv(group_file_path)

    def clean_id(s):
        return (
            str(s)
            .replace('.parquet', '')
            .replace('_cleaned', '')
            .strip()
            .lower()
        )

    df_recall['File_name'] = df_recall['File_name'].apply(clean_id)

    # ===============================
    # 3. CCF 数据
    # ===============================
    df_feat = df_ccf.copy()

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
    # 5. merge
    # ===============================
    df_merged = pd.merge(
        df_recall[['File_name', 'recallability_group']],
        df_feat,
        on='File_name',
        how='inner'
    )

    # ===============================
    # 6. recording-level aggregation
    # ===============================
    # occurrence -> recording
    # participant 才是 statistical unit
    # ===============================

    df_recording = df_merged.groupby(
        ['File_name', 'recallability_group']
    )[feature_list].mean().reset_index()

    # ===============================
    # 7. group summary
    # ===============================
    group_cols = ['recallability_group']

    agg_dict = {
        feat: ['mean', list]
        for feat in feature_list
    }

    df_summary = (
        df_recording
        .groupby(group_cols)
        .agg(agg_dict)
        .reset_index()
    )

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

    # n_samples
    counts = (
        df_recording
        .groupby(group_cols)
        .size()
        .reset_index(name='n_samples')
    )

    df_summary = pd.merge(
        df_summary,
        counts,
        on=group_cols
    )

    return df_summary


def main():

    # ===============================
    # 路径
    # ===============================
    group_folder = (
        THESIS_DIR + '/'
        'thesis_codes/outputs/data_analysis/recallability_groups_idt/'
    )

    ccf_folder = (
        THESIS_DIR + '/'
        'thesis_codes/outputs/time_series_analysis/ccf_results_idt/'
    )

    output_base_folder = (
        THESIS_DIR + '/'
        'thesis_codes/outputs/time_series_analysis/ccf_by_group_idt/'
    )

    os.makedirs(output_base_folder, exist_ok=True)

    # ===============================
    # CCF 文件（不同 buffer）
    # ===============================
    ccf_files = [
        f for f in glob.glob(
            os.path.join(ccf_folder, "ccf_results_buffer_*.csv")
        )
        if "buffer_0.0" not in os.path.basename(f)
    ]

    group_files = glob.glob(
        os.path.join(group_folder, "group_by_*.csv")
    )

    # ===============================
    # 分析指标
    # ===============================
    target_features = [
        'Peak Rho',
        'Latency (ms)'
    ]

    print("📢 开始 Cross-Correlation 分组分析\n")

    # ===============================
    # 遍历 buffer
    # ===============================
    for ccf_path in ccf_files:

        buffer_val = re.search(
            r'buffer_(.*)\.csv',
            os.path.basename(ccf_path)
        ).group(1)

        print(f"\n🔔 Buffer = {buffer_val}")

        df_ccf = pd.read_csv(ccf_path)

        buffer_output_folder = os.path.join(
            output_base_folder,
            f"buffer_{buffer_val}"
        )

        os.makedirs(buffer_output_folder, exist_ok=True)

        # ===============================
        # 遍历 group split
        # ===============================
        for g_path in group_files:

            g_name = os.path.basename(g_path)

            print(f"  📊 {g_name}")

            df_res = analyze_ccf_universal(
                g_path,
                df_ccf,
                target_features
            )

            save_name = (
                g_name
                .replace("group_by_", "compare_ccf_")
            )

            df_res.to_csv(
                os.path.join(buffer_output_folder, save_name),
                index=False
            )

    print("\n✅ 所有 Cross-Correlation 分析完成")


if __name__ == '__main__':
    main()