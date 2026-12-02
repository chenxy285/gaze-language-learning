import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import os
import glob
import ast
import re
from scipy import stats
from statsmodels.stats.power import TTestIndPower


def calculate_hedges_g(g1, g2):
    """计算 Hedges' g (针对样本量不平衡的效应量修正)"""
    n1, n2 = len(g1), len(g2)
    if n1 + n2 <= 2: return 0
    s_p = np.sqrt(((n1 - 1) * np.var(g1, ddof=1) + (n2 - 1) * np.var(g2, ddof=1)) / (n1 + n2 - 2))
    if s_p == 0: return 0
    d = (np.mean(g1) - np.mean(g2)) / s_p
    correction = 1 - (3 / (4 * (n1 + n2) - 9))
    return d * correction


def calculate_post_hoc_power(g, n_high, n_low):
    """
    计算事后统计效力 (Post-hoc Power)
    g: 效应量 (Hedges' g)
    n_high: 第一组样本量
    n_low: 第二组样本量
    """
    if n_high <= 0 or n_low <= 0 or abs(g) < 1e-6:
        return 0

    analysis = TTestIndPower()
    # ratio = n_low / n_high (样本量比例)
    ratio = n_low / n_high

    # 计算 Power
    # effect_size 必须为正，solve_power 会根据 g 的绝对值计算
    power = analysis.solve_power(effect_size=abs(g), nobs1=n_high, ratio=ratio, alpha=0.05)
    return power


def run_global_stats(file_path):
    df = pd.read_csv(file_path)
    raw_cols = [c for c in df.columns if c.endswith('_raw')]
    file_name = os.path.basename(file_path)
    meta_match = re.search(r'compare_(.+)\.csv', file_name)
    analysis_meta = meta_match.group(1) if meta_match else "unknown"

    global_results = []

    for col in raw_cols:
        feat_name = col.replace('_raw', '')
        all_high_samples = []
        all_low_samples = []

        # 提取数据 (保留你之前修复 nan 的逻辑)
        high_rows = df[df['recallability_group'] == 'high'][col]
        for val in high_rows:
            if pd.isna(val) or val == "" or val == "[]": continue
            fixed_val = str(val).replace('nan', 'None')
            try:
                samples = ast.literal_eval(fixed_val)
                all_high_samples.extend([x for x in samples if x is not None])
            except:
                continue

        low_rows = df[df['recallability_group'] == 'low'][col]
        for val in low_rows:
            if pd.isna(val) or val == "" or val == "[]": continue
            fixed_val = str(val).replace('nan', 'None')
            try:
                samples = ast.literal_eval(fixed_val)
                all_low_samples.extend([x for x in samples if x is not None])
            except:
                continue

        if len(all_high_samples) < 3 or len(all_low_samples) < 3:
            continue

        # --- 1. Shapiro-Wilk ---
        try:
            _, p_shapiro_h = stats.shapiro(all_high_samples)
            _, p_shapiro_l = stats.shapiro(all_low_samples)
            is_normal = (p_shapiro_h > 0.05) and (p_shapiro_l > 0.05)
        except:
            is_normal = False

        # --- 2. 差异性检验 ---
        if is_normal:
            t_stat, p_val = stats.ttest_ind(all_high_samples, all_low_samples, equal_var=False)
            test_type = "Welch-T"
        else:
            u_stat, p_val = stats.mannwhitneyu(all_high_samples, all_low_samples, alternative='two-sided')
            test_type = "MW-U"

        # --- 3. 计算 Hedges' g ---
        g_val = calculate_hedges_g(all_high_samples, all_low_samples)

        # --- 4. 计算 Power (新增) ---
        power_val = calculate_post_hoc_power(g_val, len(all_high_samples), len(all_low_samples))

        # --- 5. 结果汇总 ---
        global_results.append({
            'Analysis_Type': analysis_meta,
            'Feature': feat_name,
            'Test_Used': test_type,
            'N_High': len(all_high_samples),
            'N_Low': len(all_low_samples),
            'Mean_High': np.mean(all_high_samples),
            'Mean_Low': np.mean(all_low_samples),
            'P_Value': p_val,
            'Hedges_g': g_val,
            'Post_Hoc_Power': power_val,  # 新增列
            'Significance': '*' if p_val < 0.05 else ('**' if p_val < 0.01 else 'ns')
        })

    return pd.DataFrame(global_results)


def main():
    input_base = OUTPUTS_DIR + '/data_analysis/features_by_group_idt/'
    output_path = OUTPUTS_DIR + '/data_analysis/features_statistical_report_idt.csv'

    all_files = glob.glob(os.path.join(input_base, "**", "compare_*.csv"), recursive=True)
    all_reports = []

    for file_path in all_files:
        parent_dir = os.path.basename(os.path.dirname(file_path))
        print(f"🔄 Processing: {parent_dir} -> {os.path.basename(file_path)}")
        report_df = run_global_stats(file_path)
        if not report_df.empty:
            report_df['Source_Buffer'] = parent_dir
            all_reports.append(report_df)

    if all_reports:
        final_table = pd.concat(all_reports, ignore_index=True)
        # 更新列顺序，加入 Post_Hoc_Power
        cols = ['Source_Buffer', 'Analysis_Type', 'Feature', 'Test_Used', 'N_High', 'N_Low',
                'Mean_High', 'Mean_Low', 'P_Value', 'Hedges_g', 'Post_Hoc_Power', 'Significance']
        final_table = final_table[cols]
        final_table = final_table.sort_values(by=['P_Value', 'Hedges_g'], ascending=[True, False])
        final_table.to_csv(output_path, index=False)
        print(f"\n✨ Global Statistical Report (with Power) saved to: {output_path}")
    else:
        print("❌ No data found to analyze.")


if __name__ == '__main__':
    main()