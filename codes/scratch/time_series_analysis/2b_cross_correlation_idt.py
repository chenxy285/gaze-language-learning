import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import os
import glob
from scipy import signal, stats

# ==========================================
# 1. 路径配置
# ==========================================
# 指向你刚才生成的包含全量序列的 CSV 文件夹
INPUT_DIR = OUTPUTS_DIR + '/time_series_analysis/sequences_idt/'
# 输出统计结果的文件夹
OUTPUT_DIR = OUTPUTS_DIR + '/time_series_analysis/ccf_results_idt/'
FPS = 29.97002997002997


def run_cross_correlation(gesture_seq_str, gaze_seq_str, row, fs=FPS):
    """
    接收逗号分隔的字符串序列，计算互相关指标
    """
    # 转换为数组
    x = np.fromstring(gesture_seq_str, sep=',', dtype=int)
    y = np.fromstring(gaze_seq_str, sep=',', dtype=int)
    N = len(x)

    # 异常处理：如果是全零或长度不足，返回空值
    # if np.sum(x) == 0 or np.sum(y) == 0:
    #     return {"Peak Rho": np.nan, "Latency (ms)": np.nan, "P-value": np.nan, "Is Significant": False}
    if np.sum(x) == 0 or np.sum(y) == 0:
        return {
            "Peak Rho": 0,
            "Latency (ms)": np.nan,
            "P-value": 1.0,
            "Is Significant": False
        }


    # 1. 去均值
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)

    # 2. 计算互相关
    corr = signal.correlate(x_centered, y_centered, mode='full')
    lags = signal.correlation_lags(len(x), len(y), mode='full')

    # 3. Pearson 归一化
    norm_factor = np.sqrt(np.sum(x_centered ** 2) * np.sum(y_centered ** 2))
    # if norm_factor == 0:
    #     return {"Peak Rho": np.nan, "Latency (ms)": np.nan, "P-value": np.nan, "Is Significant": False}
    if norm_factor == 0:
        return {
            "Peak Rho": 0,
            "Latency (ms)": np.nan,
            "P-value": 1.0,
            "Is Significant": False
        }
    norm_corr = corr / norm_factor

    # 4. 提取峰值
    max_idx = np.argmax(norm_corr)
    peak_rho = norm_corr[max_idx]
    peak_lag = lags[max_idx]
    latency_ms = peak_lag * (1000 / fs)

    # 5. 计算显著性 (EDOF 修正后的 P-value)
    # 计算一阶自相关系数用于修正自由度
    # r1_x = np.corrcoef(x[:-1], x[1:])[0, 1] if N > 2 else 0
    # r1_y = np.corrcoef(y[:-1], y[1:])[0, 1] if N > 2 else 0

    # 计算一阶自相关系数用于修正自由度
    # 对于极 sparse 或 constant-like sequence，安全处理 autocorrelation

    if N > 2 and np.std(x[:-1]) > 0 and np.std(x[1:]) > 0:
        r1_x = np.corrcoef(x[:-1], x[1:])[0, 1]
    else:
        r1_x = 0

    if N > 2 and np.std(y[:-1]) > 0 and np.std(y[1:]) > 0:
        r1_y = np.corrcoef(y[:-1], y[1:])[0, 1]
    else:
        r1_y = 0


    # # =========================
    # # DEBUG autocorrelation
    # # =========================
    #
    # r1_x = 0
    # r1_y = 0
    #
    # if N > 2:
    #
    #     x1 = x[:-1]
    #     x2 = x[1:]
    #
    #     y1 = y[:-1]
    #     y2 = y[1:]
    #
    #     # ---- DEBUG X ----
    #     if np.std(x1) == 0 or np.std(x2) == 0:
    #
    #         print("\n⚠️ X autocorr issue detected")
    #         print("File:", row['File_name'])
    #         print("Word:", row['Word'])
    #         print("Occurrence:", row['Occurrence'])
    #
    #         print("x:", x)
    #         print("x[:-1]:", x1)
    #         print("x[1:]:", x2)
    #
    #         print("std(x[:-1]):", np.std(x1))
    #         print("std(x[1:]):", np.std(x2))
    #
    #     else:
    #         r1_x = np.corrcoef(x1, x2)[0, 1]
    #
    #     # ---- DEBUG Y ----
    #     if np.std(y1) == 0 or np.std(y2) == 0:
    #
    #         print("\n⚠️ Y autocorr issue detected")
    #         print("File:", row['File_name'])
    #         print("Word:", row['Word'])
    #         print("Occurrence:", row['Occurrence'])
    #
    #         print("y:", y)
    #         print("y[:-1]:", y1)
    #         print("y[1:]:", y2)
    #
    #         print("std(y[:-1]):", np.std(y1))
    #         print("std(y[1:]):", np.std(y2))
    #
    #     else:
    #         r1_y = np.corrcoef(y1, y2)[0, 1]

    # 计算有效自由度 (Effective N)
    # 如果自相关为正，有效自由度会减小，这会使显著性检验更保守
    n_eff = N * (1 - r1_x * r1_y) / (1 + r1_x * r1_y)
    n_eff = max(2, n_eff)

    df_eff = n_eff - 2
    t_stat = peak_rho * np.sqrt(df_eff / (1 - peak_rho ** 2 + 1e-10))  # 加极小值防除0
    p_value = stats.t.sf(np.abs(t_stat), df_eff) * 2

    return {
        "Peak Rho": peak_rho,
        "Latency (ms)": latency_ms,
        "P-value": p_value,
        "Is Significant": p_value < 0.05
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sequence_files = glob.glob(os.path.join(INPUT_DIR, "time_series_vectors_buffer_*.csv"))

    for seq_path in sequence_files:
        print(f"\n📈 正在计算互相关: {os.path.basename(seq_path)}")
        df = pd.read_csv(seq_path)
        results = []

        for idx, row in df.iterrows():
            res = run_cross_correlation(row['Gesture_Sequence'], row['Gaze_Sequence'], row)
            res.update({'File_name': row['File_name'],'Word': row['Word'],'Occurrence': row['Occurrence'] })
            results.append(res)

        res_df = pd.DataFrame(results)
        out_name = os.path.basename(seq_path).replace("time_series_vectors", "ccf_results")
        res_df.to_csv(os.path.join(OUTPUT_DIR, out_name), index=False)
        print(f"✅ 计算完成，结果保存至: {out_name}")


if __name__ == '__main__':
    main()