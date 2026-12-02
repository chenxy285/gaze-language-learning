# This script is to extract features by recallability groups, including general features in each group and window
# features around gesture timings.
# The outputs are saved at: outputs/data_analysis/features_by_group

import pandas as pd
import os
import glob
import re


def analyze_recallability_features_universal(group_file_path, df_features, feature_list):
    """
    自适应分析函数：在保留均值统计的同时，增加一列存储原始样本值的 List。
    """
    # --- 1. 解析文件名元数据 (保持不变) ---
    file_name_raw = os.path.basename(group_file_path)
    parts = file_name_raw.replace('group_by_', '').replace('.csv', '').split('_')

    if 'totale' in parts:
        analysis_level = 'total';
        difficulty = 'total';
        rule = parts[-1]
    else:
        analysis_level = 'word_level';
        difficulty = parts[1];
        rule = parts[-1]

    # --- 2. 读取并标准化 ID (保持不变) ---
    df_recall = pd.read_csv(group_file_path)

    def clean_id(s):
        return str(s).replace('.parquet', '').replace('_cleaned', '').strip().lower()

    df_recall['File_name'] = df_recall['File_name'].apply(clean_id)

    # --- 3. 准备特征数据 (保持不变) ---
    df_feat = df_features.copy()
    feat_file_col = 'filename' if 'filename' in df_feat.columns else 'File_name'
    df_feat[feat_file_col] = df_feat[feat_file_col].apply(clean_id)

    # --- 4. 单词模式过滤 (保持不变) ---
    if analysis_level == 'word_level':
        difficulty_map = {
            'easy': ['Naja', 'Bowo', 'Nopo'],
            'medium': ['Jota', 'Viro', 'Wefu'],
            'hard': ['Smusi', 'Klufy', 'Bripa']
        }
        target_words = difficulty_map.get(difficulty.lower(), [])
        df_feat = df_feat[df_feat['Word'].isin(target_words)]

    # --- 5. 合并数据 ---
    df_merged = pd.merge(
        df_recall[['File_name', 'recallability_group']],
        df_feat,
        left_on='File_name', right_on=feat_file_col,
        how='inner'
    )

    # --- 6. 核心逻辑修改：分组并同时提取 Mean 和 Raw List ---
    group_cols = ['Story', 'Condition', 'recallability_group']

    # 构建一个 dict，告诉 pandas 每一列我们要：1. 算均值 2. 存成 list
    agg_dict = {feat: ['mean', list] for feat in feature_list}

    # 执行聚合
    df_summary = df_merged.groupby(group_cols).agg(agg_dict).reset_index()

    # 展平多级列名 (MultiIndex)
    # 转换后列名会变成：'mean_fix_dur_avg', 'mean_fix_dur_raw', 'max_fix_dur_avg' ...
    new_cols = []
    for col in df_summary.columns:
        if col[0] in group_cols:
            new_cols.append(col[0])  # 保留 Story, Condition, group
        else:
            suffix = 'avg' if col[1] == 'mean' else 'raw'
            new_cols.append(f"{col[0]}_{suffix}")
    df_summary.columns = new_cols

    # --- 7. 注入元数据 ---
    df_summary['Difficulty_Type'] = difficulty
    df_summary['Split_Rule'] = rule

    # 样本量统计
    counts = df_merged.groupby(group_cols).size().reset_index(name='n_samples')
    df_summary = pd.merge(df_summary, counts, on=group_cols)

    return df_summary

def main():
    # 1. 路径配置
    group_folder = '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/data_analysis/recallability_groups_idt/'
    output_base_folder = '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/data_analysis/features_by_group_idt/'

    # 加载全视频特征表 (固定的)
    df_features_full = pd.read_csv(
        '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/features_idt/features_matched_idt.csv')

    # 获取所有不同 buffer 的手势特征文件
    gesture_feat_files = glob.glob(
        '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/features_idt/gesture_features_matched_idt_*.csv')

    # 获取所有分组标准文件
    all_group_files = glob.glob(os.path.join(group_folder, "group_by_*.csv"))

    # ---------------------------------------------------------
    # 阶段 1：处理全视频分析 (General Analysis)
    # ---------------------------------------------------------
    print("📢 阶段 1：正在处理全视频 (General) 总体分析...")

    # 筛选出总分相关的分组文件
    general_group_files = [f for f in all_group_files if 'totale_verbale_score' in f]
    general_output_folder = os.path.join(output_base_folder, "general")
    os.makedirs(general_output_folder, exist_ok=True)

    for g_path in general_group_files:
        g_name = os.path.basename(g_path)
        print(f"📊 正在分析 (General): {g_name}")

        target_features = ['num_fix', 'mean_fix_dur', 'min_fix_dur', 'max_fix_dur',
       'median_fix_dur', 'std_fix_dur', 'mean_sac_amp', 'min_sac_amp',
       'max_sac_amp', 'median_sac_amp', 'std_sac_amp']
        # 调用你的分析函数
        df_res = analyze_recallability_features_universal(g_path, df_features_full, target_features)

        save_name = g_name.replace("group_by_", "compare_")
        df_res.to_csv(os.path.join(general_output_folder, save_name), index=False)

    print(f"✅ 阶段 1 完成，全视频结果存放在: {general_output_folder}\n")
    print("=" * 50 + "\n")

    # ---------------------------------------------------------
    # 阶段 2：批量处理各 Buffer 的手势分析 (Gesture Analysis)
    # ---------------------------------------------------------
    print("📢 阶段 2：正在批量处理不同 Buffer 的手势单词分析...")

    # 筛选出手势相关的分组文件 (排除总分)
    gesture_group_files = [f for f in all_group_files if 'totale_verbale_score' not in f]

    for feat_file_path in gesture_feat_files:
        # 提取 buffer 值 (如 1.0, 1.5, 4.0)
        buffer_val = re.search(r'matched_(.+)\.csv', os.path.basename(feat_file_path)).group(1)
        print(f"🔔 正在处理 Buffer: {buffer_val}")

        # 加载当前 buffer 的手势特征表
        df_features_gesture = pd.read_csv(feat_file_path)

        # 为当前 buffer 创建独立文件夹
        buffer_output_folder = os.path.join(output_base_folder, f"gesture_buffer_{buffer_val}")
        os.makedirs(buffer_output_folder, exist_ok=True)

        for g_path in gesture_group_files:
            g_name = os.path.basename(g_path)
            print(f"  🎯 正在分析 ({buffer_val}s): {g_name}")

            target_features = ['num_fix_total', 'mean_fix_dur',
       'std_fix_dur', 'median_fix_dur', 'max_fix_dur', 'min_fix_dur',
       'mean_sac_amp', 'std_sac_amp', 'median_sac_amp', 'max_sac_amp',
       'min_sac_amp', 'Valid_Occurrences']

            # 调用你的分析函数
            df_feature_results = analyze_recallability_features_universal(g_path, df_features_gesture, target_features)

            save_name = g_name.replace("group_by_", "compare_")
            df_feature_results.to_csv(os.path.join(buffer_output_folder, save_name), index=False)

    print("\n" + "=" * 50)
    print("✅ 所有批量分析已圆满完成！")


if __name__ == '__main__':
    main()