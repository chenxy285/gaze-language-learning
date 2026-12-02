import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import os

# --- 1. 配置：升级为三级映射 (Story -> Condition -> Word) ---
# 请根据你的实际视频标注填充对应的秒数
GESTURE_TIMESTAMPS = {
    'stad': {
        'complex': {
            'Smusi': [(48.0, 50.0), (81.0, 83.0), (370.0, 373.0)],
            'Naja':  [(148.0, 150.0), (234.0, 236.0), (246.0, 248.0)],
            'Jota':  [(177.0, 179.0), (184.0, 186.0), (228.0, 230.0)]
        },
        'simpel': {
            'Smusi': [(48.0, 50.0), (81.0, 83.0), (370.0, 373.0)],
            'Naja':  [(148.0, 150.0), (234.0, 236.0), (246.0, 248.0)],
            'Jota':  [(177.0, 179.0), (184.0, 186.0), (228.0, 230.0)]
        }
    },
    'kasteel': {
        'complex': {
            'Viro':  [(11.0, 13.0), (14.0, 16.0), (426.0, 429.0)],
            'Bowo':  [(178.0, 181.0), (215.0, 217.0), (259.0, 262.0)],
            'Klufy': [(204.0, 208.0), (225.0, 227.0), (286.0, 288.0)]
        },
        'simpel': {
            'Viro':  [(11.0, 13.0), (14.0, 16.0), (426.0, 429.0)],
            'Bowo':  [(178.0, 181.0), (214.0, 217.0), (259.0, 262.0)],
            'Klufy': [(204.0, 207.0), (224.0, 227.0), (286.0, 288.0)]
        }
    },
    'piraat': {
        'complex': {
            'Wefu':  [(36.0, 40.0), (149.0, 151.0), (190.0, 193.0)],
            'Bripa': [(49.0, 52.0), (176.0, 179.0), (321.0, 323.0)],
            'Nopo':  [(89.0, 92.0), (366.0, 369.0), (400.0, 403.0)]
        },
        'simpel': {
            'Wefu':  [(34.0, 37.0), (146.0, 148.0), (187.0, 189.0)],
            'Bripa': [(46.0, 48.0), (174.0, 176.0), (319.0, 321.0)],
            'Nopo':  [(87.0, 90.0), (364.0, 365.0), (397.0, 399.0)]
        }
    }
}

# 保持不变
DIFFICULTY_MAPPING = {
    'stad': {'score_hard': 'verbale score 1', 'score_medium': 'verbale score 3', 'score_easy': 'verbale score 2'},
    'kasteel': {'score_hard': 'verbale score 3', 'score_medium': 'verbale score 1', 'score_easy': 'verbale score 2'},
    'piraat': {'score_hard': 'verbale score 2', 'score_medium': 'verbale score 1', 'score_easy': 'verbale score 3'}
}

# 保持不变
WORD_TO_SCORE_COL = {
    'Smusi': 'verbale score 1', 'Naja': 'verbale score 2', 'Jota': 'verbale score 3',
    'Viro': 'verbale score 1', 'Bowo': 'verbale score 2', 'Klufy': 'verbale score 3',
    'Wefu': 'verbale score 1', 'Bripa': 'verbale score 2', 'Nopo': 'verbale score 3'
}


# --- 2. 核心特征提取函数 (保持原有逻辑) ---
def features_extract(df):
    fixations = df[(df["Eye movement type"] == "Fixation") & (df["Gaze event duration"] >= 100)]
    num_fix = fixations['Eye movement type index'].nunique()
    fix_durations = fixations.groupby("Eye movement type index")["Gaze event duration"].first()

    if fix_durations.empty:
        return {
            "num_fix": 0, "mean_fix_dur": np.nan, "min_fix_dur": np.nan, "max_fix_dur": np.nan,
            "median_fix_dur": np.nan, "std_fix_dur": np.nan, "mean_sac_amp": np.nan,
            "min_sac_amp": np.nan, "max_sac_amp": np.nan, "median_sac_amp": np.nan, "std_sac_amp": np.nan
        }

    stats_fix = {
        "num_fix": num_fix,
        "mean_fix_dur": fix_durations.mean(),
        "min_fix_dur": fix_durations.min(),
        "max_fix_dur": fix_durations.max(),
        "median_fix_dur": fix_durations.median(),
        "std_fix_dur": fix_durations.std()
    }

    fix_points = fixations.groupby("Eye movement type index")[["Fixation point X", "Fixation point Y",
                                                               "Recording timestamp"]].first()
    fix_points = fix_points.sort_values("Recording timestamp", ascending=True)
    dx = fix_points["Fixation point X"].diff()
    dy = fix_points["Fixation point Y"].diff()
    saccades = np.sqrt(dx ** 2 + dy ** 2).dropna()

    if not saccades.empty:
        stats_sac = {
            "mean_sac_amp": saccades.mean(),
            "min_sac_amp": saccades.min(),
            "max_sac_amp": saccades.max(),
            "median_sac_amp": saccades.median(),
            "std_sac_amp": saccades.std()
        }
    else:
        stats_sac = {k: np.nan for k in ["mean_sac_amp", "min_sac_amp", "max_sac_amp", "median_sac_amp", "std_sac_amp"]}

    stats_fix.update(stats_sac)
    return stats_fix



def main():
    input_path = OUTPUTS_DIR + '/gaze_learn_processing/recordings_with_scores_idt.parquet'
    df_all = pd.read_parquet(input_path)

    BUFFER_S = 1.0
    unique_files = df_all['File_name'].unique()
    # unique_files = df_all['File_name'].unique()[99:100] # for testing

    full_video_results = []
    gesture_window_results = []

    print(f"🚀 开始执行：双条件时间戳适配...")

    for i, fname in enumerate(unique_files):
        df_file = df_all[df_all['File_name'] == fname]
        story_raw = df_file['Story'].iloc[0]
        story_key = story_raw.lower()
        condition_raw = df_file['Condition'].iloc[0]
        condition_key = condition_raw.lower()

        # 提取注入的时间锚点列
        if 'Video_Start_TS' in df_file.columns:
            v_start_ts = df_file['Video_Start_TS'].iloc[0]
        else:
            v_start_row = df_file[df_file['Event'] == 'VideoStimulusStart']
            v_start_ts = v_start_row['Recording timestamp'].iloc[0] if not v_start_row.empty else None

        # --- 任务 1: 全视频特征 ---
        meta_full = {
            "File_name": fname,
            "Participant": df_file['Participant'].iloc[0],
            "Story": story_raw,
            "Condition": condition_raw,
            "Session_order": df_file['Session_order'].iloc[0]
        }
        score_cols = [c for c in df_file.columns if 'score' in c.lower()]
        for col in score_cols:
            meta_full[col.replace(" ", "_")] = df_file[col].iloc[0]

        if story_key in DIFFICULTY_MAPPING:
            m = DIFFICULTY_MAPPING[story_key]
            meta_full['score_hard'] = df_file[m['score_hard']].iloc[0]
            meta_full['score_medium'] = df_file[m['score_medium']].iloc[0]
            meta_full['score_easy'] = df_file[m['score_easy']].iloc[0]

        meta_full.update(features_extract(df_file))
        full_video_results.append(meta_full)

        # --- 任务 2: 手势窗口特征 ---
        if v_start_ts is not None and story_key in GESTURE_TIMESTAMPS:
            if condition_key in GESTURE_TIMESTAMPS[story_key]:
                current_timestamps = GESTURE_TIMESTAMPS[story_key][condition_key]

                for word, time_pairs in current_timestamps.items():
                    window_results = []
                    row_gest = {
                        "File_name": fname,
                        "Participant": meta_full["Participant"],
                        "Story": story_raw,
                        "Condition": condition_raw,
                        "Session_order": meta_full["Session_order"],
                        "Word": word,
                        "Word_Score": df_file[WORD_TO_SCORE_COL[word]].iloc[0] if word in WORD_TO_SCORE_COL else np.nan
                    }

                    # 1. 循环提取每一次出现的明细列 (Occ 1, 2, 3)
                    for idx, (rel_start, rel_end) in enumerate(time_pairs):
                        occ_num = idx + 1
                        t1 = v_start_ts + (rel_start - BUFFER_S) * 1000000
                        t2 = v_start_ts + (rel_end + BUFFER_S) * 1000000

                        df_window = df_file[(df_file['Recording timestamp'] >= t1) &
                                            (df_file['Recording timestamp'] <= t2)]

                        win_feat = features_extract(df_window)
                        window_results.append(win_feat)

                        # 存入明细列
                        row_gest[f"occ{occ_num}_range"] = f"{rel_start}-{rel_end}"
                        for feat_name, feat_val in win_feat.items():
                            row_gest[f"occ{occ_num}_{feat_name}"] = feat_val

                    # 2. 【核心修正：缩进对齐】等三次循环都完了，再计算汇总数据
                    df_temp = pd.DataFrame(window_results)
                    if not df_temp.empty and df_temp['num_fix'].sum() > 0:
                        aggregated_feats = {
                            "num_fix_total": df_temp["num_fix"].sum(),
                            "num_fix_avg": df_temp["num_fix"].mean(),
                            "mean_fix_dur": df_temp["mean_fix_dur"].mean(),
                            "std_fix_dur": df_temp["std_fix_dur"].mean(),
                            "median_fix_dur": df_temp["median_fix_dur"].mean(),
                            "max_fix_dur": df_temp["max_fix_dur"].mean(),
                            "min_fix_dur": df_temp["min_fix_dur"].mean(),
                            "mean_sac_amp": df_temp["mean_sac_amp"].mean(),
                            "std_sac_amp": df_temp["std_sac_amp"].mean(),
                            "median_sac_amp": df_temp["median_sac_amp"].mean(),
                            "max_sac_amp": df_temp["max_sac_amp"].mean(),
                            "min_sac_amp": df_temp["min_sac_amp"].mean()
                        }
                    else:
                        all_stat_cols = ["num_fix_total", "num_fix_avg", "mean_fix_dur", "std_fix_dur",
                                         "median_fix_dur", "max_fix_dur", "min_fix_dur", "mean_sac_amp",
                                         "std_sac_amp", "median_sac_amp", "max_sac_amp", "min_sac_amp"]
                        aggregated_feats = {k: np.nan for k in all_stat_cols}
                        aggregated_feats["num_fix_total"] = 0

                    # 3. 更新到结果行并记录有效次数
                    row_gest.update(aggregated_feats)
                    row_gest["Valid_Occurrences"] = df_temp[df_temp['num_fix'] > 0].shape[0]
                    gesture_window_results.append(row_gest)

        if (i + 1) % 10 == 0:
            print(f"Progress: {i + 1}/{len(unique_files)} processed.")

    # 保存
    output_base = OUTPUTS_DIR + '/gaze_learn_processing/features_idt/'
    os.makedirs(
        output_base,
        exist_ok=True
    )
    pd.DataFrame(full_video_results).to_csv(f'{output_base}features_matched_idt.csv', index=False)
    pd.DataFrame(gesture_window_results).to_csv(f'{output_base}gesture_features_matched_idt_{BUFFER_S}.csv',
                                                index=False)

    print("-" * 50)
    print(f"✅ 处理完成！明细已展开为列。")


if __name__ == '__main__':
    main()