import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
import ast


def format_formal_name(text):
    """处理缩写并确保仅首字母大写"""
    if pd.isna(text): return ""
    replacements = {
        'fix': 'fixation', 'dur': 'duration', 'sac': 'saccade',
        'amp': 'amplitude', '_': ' '
    }
    temp = str(text).lower()
    for short, full in replacements.items():
        temp = temp.replace(short, full)
    # 处理 buffer 单位
    if 'buffer' in temp and not temp.endswith('s'):
        temp = temp + 's'
    return temp.capitalize()


def draw_discrete_visualization(plot_data, feature, buffer, analysis, g_val, p_val, p_power, save_path):
    # 解析参数
    parts = analysis.split('_')
    score_info = " ".join(parts[:2])  # score easy
    measure_info = parts[-1]  # median

    formal_feat = format_formal_name(feature)
    formal_score = format_formal_name(score_info)
    formal_measure = format_formal_name(measure_info)
    formal_buffer = format_formal_name(buffer)

    plt.figure(figsize=(5.5, 5.5))
    cross_tab = pd.crosstab(plot_data['Group'], plot_data['Value'], normalize='index')
    colors = sns.color_palette("Set2", n_colors=len(cross_tab.columns))
    ax = cross_tab.plot(kind='bar', stacked=True, color=colors, ax=plt.gca(), width=0.6)

    # 极简标题：Feature \n (Score | Measure | Buffer)
    title_str = f"{formal_feat}\n({formal_score} | {formal_measure.lower()} | {formal_buffer.lower()})"
    plt.title(title_str, fontsize=11, pad=10)

    plt.ylabel("Proportion of participants", fontsize=10)
    plt.xlabel(f"g={g_val:.2f}, p={p_val:.4f}, power={p_power:.2f}", fontsize=10)
    plt.xticks(rotation=0, fontsize=9)

    for p in ax.patches:
        width, height = p.get_width(), p.get_height()
        if height > 0.05:
            ax.text(p.get_x() + width / 2., p.get_y() + height / 2.,
                    f'{height:.0%}', ha='center', va='center', fontsize=9, color='white')

    plt.legend(title="Captured windows", bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_robust_boxplots(report_path, input_base, output_dir):
    report = pd.read_csv(report_path)
    avg_power = report['Post_Hoc_Power'].mean()

    robust_results = report[
        (report['Significance'] != 'ns') &
        (report['Post_Hoc_Power'] > avg_power) &
        (report['Hedges_g'].abs() > 0.2)
        ]

    if not os.path.exists(output_dir): os.makedirs(output_dir)
    sns.set_theme(style="whitegrid")

    for idx, row in robust_results.iterrows():
        buffer, analysis, feature = row['Source_Buffer'], row['Analysis_Type'], row['Feature']
        g_val, p_val, p_power = row['Hedges_g'], row['P_Value'], row['Post_Hoc_Power']

        file_path = os.path.join(input_base, buffer, f"compare_{analysis}.csv")
        if not os.path.exists(file_path): continue
        df_raw = pd.read_csv(file_path)
        col_name = f"{feature}_raw"

        def extract_samples(group_name):
            samples_list = []
            rows = df_raw[df_raw['recallability_group'] == group_name][col_name]
            for val in rows:
                if pd.isna(val) or val == "" or val == "[]": continue
                try:
                    s = ast.literal_eval(str(val).replace('nan', 'None'))
                    samples_list.extend([x for x in s if x is not None])
                except:
                    continue
            return samples_list

        high_data, low_data = extract_samples('high'), extract_samples('low')
        if not high_data or not low_data: continue

        plot_data = pd.DataFrame({
            'Value': high_data + low_data,
            'Group': ['High recall'] * len(high_data) + ['Low recall'] * len(low_data)
        })

        # 标题解析
        parts = analysis.split('_')
        score_info = " ".join(parts[:2])
        measure_info = parts[-1]

        formal_feat = format_formal_name(feature)
        formal_score = format_formal_name(score_info)
        formal_measure = format_formal_name(measure_info)
        formal_buffer = format_formal_name(buffer)

        save_name = f"{buffer}_{analysis}_{feature.replace('/', '_')}.png"
        full_save_path = os.path.join(output_dir, save_name)

        if 'valid_occurrences' in feature.lower():
            draw_discrete_visualization(plot_data, feature, buffer, analysis, g_val, p_val, p_power, full_save_path)
        else:
            plt.figure(figsize=(5, 6))
            ax = sns.boxplot(x='Group', y='Value', data=plot_data, palette="Set2", width=0.5, showfliers=False)
            sns.stripplot(x='Group', y='Value', data=plot_data, color=".3", size=4, alpha=0.4)

            # 极简标题格式
            title_str = f"{formal_feat}\n({formal_score} | {formal_measure.lower()} | {formal_buffer.lower()})"
            plt.title(title_str, fontsize=11, pad=10)

            plt.ylabel("Value", fontsize=10)
            plt.xlabel(f"g={g_val:.2f}, p={p_val:.4f}, power={p_power:.2f}", fontsize=10)
            plt.xticks(fontsize=9)
            plt.yticks(fontsize=9)

            plt.savefig(full_save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✅ Generated: {save_name}")


if __name__ == '__main__':
    REPORT = OUTPUTS_DIR + '/data_analysis/features_statistical_report.csv'
    INPUT_BASE = OUTPUTS_DIR + '/data_analysis/features_by_group/'
    OUTPUT_DIR = OUTPUTS_DIR + '/data_analysis/visual/stats_test_plots/'
    generate_robust_boxplots(REPORT, INPUT_BASE, OUTPUT_DIR)