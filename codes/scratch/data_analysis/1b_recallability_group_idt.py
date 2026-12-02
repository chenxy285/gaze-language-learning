# This script is to separate recallability groups by different scores and measures.
# All the outputs are saved at: outputs/data_analysis/recallability_groups

import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd
import os
import glob



def get_recallability_df(df, score_to_use='Totale verbale score', rule='mean'):
    """
    根据指定规则将录制文件划分为 High/Low Recallability 组。

    Parameters:
    df: 包含分数的大表 (df_final 或 df_features)
    score_to_use: 用于划分分数的列名
    rule: 划分规则。支持 'mean', 'median', 或具体的数字 (int/float)
    """

    # 1. 提取文件级别的数据（去重，确保一个文件只对应一个分数）
    file_summary = df.drop_duplicates(subset=['File_name']).copy()

    # 2. 根据 rule 计算或设定 Benchmark (阈值)
    if rule == 'mean':
        # 动态计算每个任务的均值
        benchmarks = file_summary.groupby(['Story', 'Condition'])[score_to_use].mean().reset_index()
        benchmarks.rename(columns={score_to_use: 'benchmark_value'}, inplace=True)
        file_summary = pd.merge(file_summary, benchmarks, on=['Story', 'Condition'], how='left')

    elif rule == 'median':
        # 动态计算每个任务的中位数
        benchmarks = file_summary.groupby(['Story', 'Condition'])[score_to_use].median().reset_index()
        benchmarks.rename(columns={score_to_use: 'benchmark_value'}, inplace=True)
        file_summary = pd.merge(file_summary, benchmarks, on=['Story', 'Condition'], how='left')

    elif isinstance(rule, (int, float)):
        # 使用全局统一的数字作为阈值
        file_summary['benchmark_value'] = float(rule)

    else:
        raise ValueError("Rule must be 'mean', 'median', or a numeric value (int/float).")

    # 3. 划分 High/Low 标签
    # 逻辑：>= 阈值为 high， < 阈值为 low
    file_summary['recallability_group'] = file_summary.apply(
        lambda row: 'high' if row[score_to_use] >= row['benchmark_value'] else 'low',
        axis=1
    )

    # 4. 定义输出列
    # 将原来的 'mean_score' 改名为 'benchmark_value' 以适配不同规则
    meta_cols = [
        'File_name', 'recallability_group', 'benchmark_value',
        'Story', 'Condition', 'Participant', 'Session_order'
    ]
    # 如果 df 里有 Recording_date 就加上
    if 'Recording_date' in df.columns:
        meta_cols.append('Recording_date')

    score_cols = [c for c in df.columns if 'verbale' in c.lower() or 'score_' in c.lower()]
    final_output_cols = list(dict.fromkeys(meta_cols + score_cols))

    # 5. 清理文件名后缀
    file_summary['File_name'] = file_summary['File_name'].str.replace('_cleaned.parquet', '', regex=False)

    return file_summary[final_output_cols]


def summarize_group_counts(folder_path):
    """
    遍历文件夹中的所有分组 CSV，统计 high 和 low 的人数。
    """
    # 获取目录下所有的 CSV 文件
    file_list = glob.glob(os.path.join(folder_path, "group_by_*.csv"))

    summary_data = []

    for file_path in sorted(file_list):
        # 提取文件名作为统计依据
        file_name = os.path.basename(file_path)

        # 读取 CSV
        df = pd.read_csv(file_path)

        # 统计分组数量
        counts = df['recallability_group'].value_counts().to_dict()

        # 提取划分维度和规则（从文件名推断）
        # 假设文件名格式为: group_by_score_hard_median.csv
        parts = file_name.replace("group_by_", "").replace(".csv", "").split("_")
        rule = parts[-1]
        score_dimension = "_".join(parts[:-1])

        summary_data.append({
            "Score Dimension": score_dimension,
            "Rule": rule,
            "High Group (N)": counts.get('high', 0),
            "Low Group (N)": counts.get('low', 0),
            "Total (N)": len(df)
        })

    # 创建汇总表
    summary_df = pd.DataFrame(summary_data)

    # 为了更美观，可以按照维度进行排序
    summary_df = summary_df.sort_values(by=["Score Dimension", "Rule"])

    return summary_df


def main():
    # 1. 改为读取你刚才生成的特征提取结果 CSV
    input_csv = OUTPUTS_DIR + '/gaze_learn_processing/features_idt/features_matched_idt.csv'

    # 2. 定义你想分析的列名 (注意这里要匹配 features_matched.csv 里的下划线命名)
    score_names = ['Totale_verbale_score', 'score_hard', 'score_medium', 'score_easy']

    # 3. 定义划分规则
    rules = ['mean', 'median', 6]

    if os.path.exists(input_csv):
        df_features = pd.read_csv(input_csv)

        for s in score_names:
            if s not in df_features.columns:
                print(f"⚠️ 跳过 {s}，因为 CSV 中不存在该列。")
                continue

            for r in rules:
                # 针对总分进行逻辑修正：如果是 18 分总分，rule 6 自动变为 18
                current_rule = r
                if s == 'Totale_verbale_score' and r == 6:
                    current_rule = 18

                # 直接传入 df_features 即可
                df_recall_groups = get_recallability_df(df_features, score_to_use=s, rule=current_rule)

                # 保存结果
                output_path = OUTPUTS_DIR + f'/data_analysis/recallability_groups_idt/'
                os.makedirs(output_path, exist_ok=True)

                filename = f'group_by_{s.lower()}_{current_rule}.csv'
                df_recall_groups.to_csv(os.path.join(output_path, filename), index=False)

                print(f'✅ Recallability groups by {s} - {current_rule} saved.')
    else:
        print(f"❌ 找不到特征文件: {input_csv}")

    # --- 执行统计 ---
    output_folder = OUTPUTS_DIR + '/data_analysis/recallability_groups_idt/'
    summary_table = summarize_group_counts(output_folder)

    # 打印结果
    print("\n📋 Recallability Groups Sample Size Summary:")
    print("-" * 75)
    print(summary_table.to_string(index=False))

    # (可选) 保存这个汇总表
    summary_table.to_csv(os.path.join(output_folder, "groups_sample_size_summary.csv"), index=False)
    print(f"\n✅ Summary table saved to: {output_folder}")


if __name__ == '__main__':
    main()
