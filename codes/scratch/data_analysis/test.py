import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd

# --- 配置路径 ---
REPORT_PATH = OUTPUTS_DIR + '/data_analysis/features_statistical_report.csv'

# 读取报告
df = pd.read_csv(REPORT_PATH)

# 1. 计算显著特征的平均 Power (p < 0.06)
sig_mask = df['Significance'] != 'ns'
avg_power = df.loc[sig_mask, 'Post_Hoc_Power'].mean()

# 2. 执行你的筛选逻辑
# 条件：p < 0.06 且 |g| > 0.2 且 (Power > 平均值 OR |g| > 0.4)
filtered_df = df[
    (sig_mask) &
    (df['Hedges_g'].abs() >= 0.2) &
    (df['Post_Hoc_Power'] >= avg_power)
].copy()

# 3. 打印结果摘要
print("-" * 50)
print(f"📊 统计概览:")
print(f"总特征行数: {len(df)}")
print(f"显著特征数 (p < 0.05): {sig_mask.sum()}")
print(f"显著特征的平均 Power: {avg_power:.4f}")
print(f"🔥 最终筛选出的 Cases 数: {len(filtered_df)}")
print("-" * 50)

# 4. 展示具体的筛选结果 (只看核心列)
if not filtered_df.empty:
    # 按照 Source_Buffer 和 Feature 排序，方便查看
    display_df = filtered_df.sort_values(['Source_Buffer', 'Feature'])
    print(display_df[['Source_Buffer', 'Analysis_Type', 'Feature', 'P_Value', 'Hedges_g', 'Post_Hoc_Power']])
else:
    print("❌ 没有符合条件的特征，请考虑放宽阈值。")