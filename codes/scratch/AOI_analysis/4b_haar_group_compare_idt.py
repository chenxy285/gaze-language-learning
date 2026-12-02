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


# --- 统计辅助函数 ---

def calculate_hedges_g(g1, g2):
    """计算 Hedges' g (针对样本量不平衡的效应量修正)"""
    n1, n2 = len(g1), len(g2)
    if n1 + n2 <= 2: return 0
    # 合并方差
    s_p = np.sqrt(((n1 - 1) * np.var(g1, ddof=1) + (n2 - 1) * np.var(g2, ddof=1)) / (n1 + n2 - 2))
    if s_p == 0: return 0
    d = (np.mean(g1) - np.mean(g2)) / s_p
    # Hedges' g 修正系数
    correction = 1 - (3 / (4 * (n1 + n2) - 9))
    return d * correction


def calculate_post_hoc_power(g, n_high, n_low):
    """计算事后统计效力 (Post-hoc Power)"""
    if n_high <= 0 or n_low <= 0 or abs(g) < 1e-6:
        return 0
    analysis = TTestIndPower()
    ratio = n_low / n_high
    try:
        power = analysis.solve_power(effect_size=abs(g), nobs1=n_high, ratio=ratio, alpha=0.05)
    except:
        power = 0
    return power


def run_aoi_stats(file_path):
    """处理单个 AOI 比较文件"""
    df = pd.read_csv(file_path)
    # 识别所有以 _raw 结尾的列
    raw_cols = [c for c in df.columns if c.endswith('_raw')]

    file_name = os.path.basename(file_path)
    # 提取元数据 (例如 score_easy_6)
    meta_match = re.search(r'compare_aoi_(.+)\.csv', file_name)
    analysis_meta = meta_match.group(1) if meta_match else "unknown"

    # 定义需要特殊处理的“均值类”指标（不补0，直接剔除缺失）
    avg_duration_features = ['Avg_Hand_Fix_Duration', 'Avg_Head_Fix_Duration']

    results = []

    for col in raw_cols:
        feat_name = col.replace('_raw', '')
        all_high_samples = []
        all_low_samples = []

        # 提取 High/Low 样本列表
        for group_label in ['high', 'low']:
            rows = df[df['recallability_group'] == group_label][col]
            target_list = all_high_samples if group_label == 'high' else all_low_samples

            for val in rows:
                if pd.isna(val) or val == "" or val == "[]":
                    continue

                # 处理 Python 列表格式字符串
                fixed_val = str(val).replace('nan', 'None')
                try:
                    samples = ast.literal_eval(fixed_val)
                    # 过滤掉 None
                    valid_samples = [x for x in samples if x is not None]

                    # ⭐ 核心逻辑：如果是比例类指标且没有数据，视为 0
                    # 如果是持续时间类指标且没有数据，保持缺失
                    if not valid_samples and feat_name not in avg_duration_features:
                        # 注意：analyze_recallability_aoi_universal 脚本中，
                        # 如果该 recording 没眼动，list 会是空的。
                        pass  # 这里由外层的 n_samples 逻辑或 fillna 补齐

                    target_list.extend(valid_samples)
                except:
                    continue

        if len(all_high_samples) < 3 or len(all_low_samples) < 3:
            continue

        # --- 1. 正态性检验 ---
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

        # --- 3. 效应量与 Power ---
        g_val = calculate_hedges_g(all_high_samples, all_low_samples)
        power_val = calculate_post_hoc_power(g_val, len(all_high_samples), len(all_low_samples))

        results.append({
            'Analysis_Type': analysis_meta,
            'Feature': feat_name,
            'Test_Used': test_type,
            'N_High': len(all_high_samples),
            'N_Low': len(all_low_samples),
            'Mean_High': np.mean(all_high_samples),
            'Mean_Low': np.mean(all_low_samples),
            'P_Value': p_val,
            'Hedges_g': g_val,
            'Post_Hoc_Power': power_val,
            'Significance': '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        })

    return pd.DataFrame(results)


def main():
    # 输入路径：上一个脚本生成的 haar_by_group 文件夹
    input_base = OUTPUTS_DIR + '/AOI_analysis/haar_by_group_idt/'
    # 输出路径
    output_path = OUTPUTS_DIR + '/AOI_analysis/haar_statistical_report_idt.csv'

    # 递归查找所有 compare_aoi_*.csv
    all_files = glob.glob(os.path.join(input_base, "**", "compare_aoi_*.csv"), recursive=True)
    all_reports = []

    print(f"🚀 开始全局 AOI 统计分析，共找到 {len(all_files)} 个文件...")

    for file_path in all_files:
        # 获取父目录名（即 buffer_0.5 等）
        parent_dir = os.path.basename(os.path.dirname(file_path))
        print(f"  🔍 Processing: {parent_dir} -> {os.path.basename(file_path)}")

        report_df = run_aoi_stats(file_path)

        if not report_df.empty:
            report_df['Source_Buffer'] = parent_dir
            all_reports.append(report_df)

    if all_reports:
        final_table = pd.concat(all_reports, ignore_index=True)

        # 整理列顺序
        cols = ['Source_Buffer', 'Analysis_Type', 'Feature', 'Test_Used', 'N_High', 'N_Low',
                'Mean_High', 'Mean_Low', 'P_Value', 'Hedges_g', 'Post_Hoc_Power', 'Significance']
        final_table = final_table[cols]

        # 排序：按 P 值升序（最显著的在前），再按效应量降序
        final_table = final_table.sort_values(by=['P_Value', 'Hedges_g'], ascending=[True, False])

        # 保存
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        final_table.to_csv(output_path, index=False)
        print(f"\n✨ 全局 AOI 统计报告已生成：\n📂 {output_path}")

        # 预览显著结果
        sig_count = len(final_table[final_table['P_Value'] < 0.05])
        print(f"📊 发现 {sig_count} 个显著特征 (p < 0.05)。")
    else:
        print("❌ 未发现可分析的数据。")


if __name__ == '__main__':
    main()