import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import os
import glob
import ast
import re

from scipy import stats
from statsmodels.stats.power import TTestIndPower


# ==========================================
# 统计辅助函数
# ==========================================

def calculate_hedges_g(g1, g2):
    """
    Hedges' g
    针对样本量不平衡的小样本修正
    """

    n1, n2 = len(g1), len(g2)

    if n1 + n2 <= 2:
        return 0

    s_p = np.sqrt(
        (
            ((n1 - 1) * np.var(g1, ddof=1)) +
            ((n2 - 1) * np.var(g2, ddof=1))
        ) / (n1 + n2 - 2)
    )

    if s_p == 0:
        return 0

    d = (np.mean(g1) - np.mean(g2)) / s_p

    correction = 1 - (3 / (4 * (n1 + n2) - 9))

    return d * correction


def calculate_post_hoc_power(g, n_high, n_low):
    """
    Post-hoc power
    """

    if n_high <= 0 or n_low <= 0 or abs(g) < 1e-6:
        return 0

    analysis = TTestIndPower()

    ratio = n_low / n_high

    try:
        power = analysis.solve_power(
            effect_size=abs(g),
            nobs1=n_high,
            ratio=ratio,
            alpha=0.05
        )

    except:
        power = 0

    return power


# ==========================================
# 主统计函数
# ==========================================

def run_ccf_stats(file_path):

    df = pd.read_csv(file_path)

    # 所有 raw columns
    raw_cols = [c for c in df.columns if c.endswith('_raw')]

    # metadata
    file_name = os.path.basename(file_path)

    meta_match = re.search(
        r'compare_ccf_(.+)\.csv',
        file_name
    )

    analysis_meta = (
        meta_match.group(1)
        if meta_match else "unknown"
    )

    results = []

    # ======================================
    # 遍历 feature
    # ======================================
    for col in raw_cols:

        feat_name = col.replace('_raw', '')

        all_high_samples = []
        all_low_samples = []

        # ==================================
        # 提取 High / Low 样本
        # ==================================
        for group_label in ['high', 'low']:

            rows = df[
                df['recallability_group'] == group_label
            ][col]

            target_list = (
                all_high_samples
                if group_label == 'high'
                else all_low_samples
            )

            for val in rows:

                if pd.isna(val) or val == "" or val == "[]":
                    continue

                fixed_val = str(val).replace('nan', 'None')

                try:
                    samples = ast.literal_eval(fixed_val)

                    # ==========================
                    # 去掉 None
                    # ==========================
                    valid_samples = [
                        x for x in samples
                        if x is not None
                    ]

                    # ==========================
                    # Latency 特殊处理
                    # latency NaN 本来就合理
                    # 不补0
                    # ==========================
                    if feat_name == 'Latency (ms)':

                        valid_samples = [
                            x for x in valid_samples
                            if pd.notna(x)
                        ]

                    target_list.extend(valid_samples)

                except:
                    continue

        # ==================================
        # 最低样本要求
        # ==================================
        if len(all_high_samples) < 3 or len(all_low_samples) < 3:
            continue

        # ==================================
        # 正态性检验
        # ==================================
        try:

            _, p_shapiro_h = stats.shapiro(all_high_samples)
            _, p_shapiro_l = stats.shapiro(all_low_samples)

            is_normal = (
                (p_shapiro_h > 0.05) and
                (p_shapiro_l > 0.05)
            )

        except:
            is_normal = False

        # ==================================
        # group difference test
        # ==================================
        if is_normal:

            t_stat, p_val = stats.ttest_ind(
                all_high_samples,
                all_low_samples,
                equal_var=False
            )

            test_type = "Welch-T"

        else:

            u_stat, p_val = stats.mannwhitneyu(
                all_high_samples,
                all_low_samples,
                alternative='two-sided'
            )

            test_type = "MW-U"

        # ==================================
        # effect size
        # ==================================
        g_val = calculate_hedges_g(
            all_high_samples,
            all_low_samples
        )

        # ==================================
        # power
        # ==================================
        power_val = calculate_post_hoc_power(
            g_val,
            len(all_high_samples),
            len(all_low_samples)
        )

        # ==================================
        # save result
        # ==================================
        results.append({

            'Analysis_Type': analysis_meta,

            'Feature': feat_name,

            'Test_Used': test_type,

            'N_High': len(all_high_samples),
            'N_Low': len(all_low_samples),

            'Mean_High': np.mean(all_high_samples),
            'Mean_Low': np.mean(all_low_samples),

            'Median_High': np.median(all_high_samples),
            'Median_Low': np.median(all_low_samples),

            'SD_High': np.std(all_high_samples),
            'SD_Low': np.std(all_low_samples),

            'P_Value': p_val,

            'Hedges_g': g_val,

            'Post_Hoc_Power': power_val,

            'Significance':
                '***' if p_val < 0.001 else
                ('**' if p_val < 0.01 else
                 ('*' if p_val < 0.05 else 'ns'))
        })

    return pd.DataFrame(results)


# ==========================================
# main
# ==========================================

def main():

    # ======================================
    # 输入路径
    # ======================================
    input_base = (
        THESIS_DIR + '/'
        'thesis_codes/outputs/time_series_analysis/ccf_by_group_idt/'
    )

    # ======================================
    # 输出路径
    # ======================================
    output_path = (
        THESIS_DIR + '/'
        'thesis_codes/outputs/time_series_analysis/'
        'ccf_statistical_report_idt.csv'
    )

    # ======================================
    # 查找 compare_ccf files
    # ======================================
    all_files = glob.glob(
        os.path.join(
            input_base,
            "**",
            "compare_ccf_*.csv"
        ),
        recursive=True
    )

    all_reports = []

    print(
        f"🚀 开始全局 CCF 统计分析，"
        f"共找到 {len(all_files)} 个文件..."
    )

    # ======================================
    # 遍历文件
    # ======================================
    for file_path in all_files:

        parent_dir = os.path.basename(
            os.path.dirname(file_path)
        )

        print(
            f"  🔍 Processing: "
            f"{parent_dir} -> "
            f"{os.path.basename(file_path)}"
        )

        report_df = run_ccf_stats(file_path)

        if not report_df.empty:

            report_df['Source_Buffer'] = parent_dir

            all_reports.append(report_df)

    # ======================================
    # 汇总
    # ======================================
    if all_reports:

        final_table = pd.concat(
            all_reports,
            ignore_index=True
        )

        cols = [

            'Source_Buffer',

            'Analysis_Type',

            'Feature',

            'Test_Used',

            'N_High',
            'N_Low',

            'Mean_High',
            'Mean_Low',

            'Median_High',
            'Median_Low',

            'SD_High',
            'SD_Low',

            'P_Value',

            'Hedges_g',

            'Post_Hoc_Power',

            'Significance'
        ]

        final_table = final_table[cols]

        # ==================================
        # 排序
        # ==================================
        final_table = final_table.sort_values(
            by=['P_Value', 'Hedges_g'],
            ascending=[True, False]
        )

        # ==================================
        # 保存
        # ==================================
        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        final_table.to_csv(
            output_path,
            index=False
        )

        print(
            f"\n✨ 全局 CCF 统计报告已生成："
            f"\n📂 {output_path}"
        )

        sig_count = len(
            final_table[
                final_table['P_Value'] < 0.05
            ]
        )

        print(
            f"📊 发现 {sig_count} 个显著结果 "
            f"(p < 0.05)"
        )

    else:

        print("❌ 未发现可分析的数据")


if __name__ == '__main__':
    main()