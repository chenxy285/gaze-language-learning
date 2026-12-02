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
import re


def format_formal_name(text):
    """
    专门针对 HAAR (AOI) 指标优化的名称处理
    """
    if pd.isna(text): return ""
    # 扩展替换字典以包含 AOI 相关术语
    replacements = {
        'fix': 'fixation', 'dur': 'duration', 'sac': 'saccade',
        'amp': 'amplitude', 'dwell': 'dwell', 'prop': 'proportion',
        'aoi': 'AOI', 'avg': 'average', 'hand': 'hand', 'head': 'head',
        'human': 'human', 'off_target': 'off-target', '_': ' '
    }
    temp = str(text).lower()
    for short, full in replacements.items():
        temp = temp.replace(short, full)

    # 特殊缩写处理
    temp = temp.replace('hit rate', 'hit rate (%)')

    # 处理 buffer 单位
    if 'buffer' in temp and not temp.endswith('s'):
        temp = temp + 's'

    return temp.capitalize()


def generate_haar_robust_plots(report_path, input_base, output_dir):
    """
    读取统计报告，自动筛选显著且具有高统计效力的 HAAR 特征并绘图
    """
    # 1. 读取统计报告
    report = pd.read_csv(report_path)

    # 计算平均 Power 作为筛选阈值（你之前的逻辑）
    avg_power = report['Post_Hoc_Power'].mean()

    # 筛选：显著 (p < 0.05) & 高效力 & 效应量 > 0.2
    robust_results = report[
        (report['Significance'] != 'ns') &
        (report['Post_Hoc_Power'] > avg_power) &
        (report['Hedges_g'].abs() > 0.2)
        ]

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    sns.set_theme(style="whitegrid")
    print(f"📊 发现 {len(robust_results)} 个符合鲁棒性标准的显著特征。开始绘图...")

    for idx, row in robust_results.iterrows():
        # 获取元数据
        # row['Source_Buffer'] 格式如 "buffer_1.0"
        buffer_folder = row['Source_Buffer']
        analysis = row['Analysis_Type']  # 格式如 "score_easy_mean"
        feature = row['Feature']  # 格式如 "Hand_Dwell_Proportion"
        g_val, p_val, p_power = row['Hedges_g'], row['P_Value'], row['Post_Hoc_Power']

        # 拼接原始数据文件路径
        # 注意：你的保存文件名是 "compare_aoi_score_easy_mean.csv"
        file_path = os.path.join(input_base, buffer_folder, f"compare_aoi_{analysis}.csv")

        if not os.path.exists(file_path):
            print(f"⚠️ 文件未找到: {file_path}")
            continue

        df_raw = pd.read_csv(file_path)
        col_name = f"{feature}_raw"  # 读取 list 格式的列

        # 2. 提取样本数据 (解析字符串列表)
        def extract_samples(group_name):
            samples_list = []
            rows = df_raw[df_raw['recallability_group'] == group_name][col_name]
            for val in rows:
                if pd.isna(val) or val == "" or val == "[]": continue
                try:
                    # 将字符串形式的 [0.1, 0.2] 转为 Python list
                    s = ast.literal_eval(str(val).replace('nan', 'None'))
                    samples_list.extend([x for x in s if x is not None])
                except:
                    continue
            return samples_list

        high_data = extract_samples('high')
        low_data = extract_samples('low')

        if not high_data or not low_data:
            continue

        # 构造绘图 DataFrame
        plot_data = pd.DataFrame({
            'Value': high_data + low_data,
            'Group': ['High recall'] * len(high_data) + ['Low recall'] * len(low_data)
        })

        # 3. 标题与标签解析
        # 从 analysis (score_easy_mean) 中分离 score info 和 measure
        parts = analysis.split('_')
        score_info = " ".join(parts[:2])  # "score easy"
        measure_info = parts[-1]  # "mean" 或 "median"

        formal_feat = format_formal_name(feature)
        formal_score = format_formal_name(score_info)
        formal_measure = format_formal_name(measure_info)
        formal_buffer = format_formal_name(buffer_folder)

        # 4. 执行绘图 (Boxplot + Stripplot)
        plt.figure(figsize=(5, 6))

        # 核心箱线图
        ax = sns.boxplot(
            x='Group', y='Value', data=plot_data,
            palette="Set2", width=0.5, showfliers=False
        )

        # 叠加散点图显示原始分布
        sns.stripplot(
            x='Group', y='Value', data=plot_data,
            color=".3", size=4, alpha=0.4, jitter=True
        )

        # 极简学术标题格式
        title_str = f"{formal_feat}\n({formal_score} | {formal_measure.lower()} | {formal_buffer.lower()})"
        plt.title(title_str, fontsize=11, pad=10)

        # 坐标轴与统计统计信息
        plt.ylabel("Measurement Value", fontsize=10)
        # 在 X 轴下方标注统计量 (Hedges' g, p-value, Power)
        plt.xlabel(f"$g={g_val:.2f}, p={p_val:.4f}, power={p_power:.2f}$", fontsize=10)

        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)

        # 保存图片
        save_name = f"{buffer_folder}_{analysis}_{feature}.png"
        full_save_path = os.path.join(output_dir, save_name)

        plt.savefig(full_save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Generated: {save_name}")


if __name__ == '__main__':
    # ===============================
    # 路径配置（请确认与你的 HAAR 统计输出一致）
    # ===============================
    HAAR_REPORT = OUTPUTS_DIR + '/AOI_analysis/haar_statistical_report.csv'
    HAAR_INPUT_BASE = OUTPUTS_DIR + '/AOI_analysis/haar_by_group/'
    HAAR_OUTPUT_DIR = OUTPUTS_DIR + '/AOI_analysis/visual/stats_test_plots/'

    generate_haar_robust_plots(HAAR_REPORT, HAAR_INPUT_BASE, HAAR_OUTPUT_DIR)