import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import os
import glob

# 配置信息保持一致
GESTURE_TIMESTAMPS = {
    'stad': {
        'complex': {
            'Smusi': [(48.0, 50.0), (81.0, 83.0), (370.0, 373.0)],
            'Naja': [(148.0, 150.0), (234.0, 236.0), (246.0, 248.0)],
            'Jota': [(177.0, 179.0), (184.0, 186.0), (228.0, 230.0)]
        },
        'simpel': {
            'Smusi': [(48.0, 50.0), (81.0, 83.0), (370.0, 373.0)],
            'Naja': [(148.0, 150.0), (234.0, 236.0), (246.0, 248.0)],
            'Jota': [(177.0, 179.0), (184.0, 186.0), (228.0, 230.0)]
        }
    },
    'kasteel': {
        'complex': {
            'Viro': [(11.0, 13.0), (14.0, 16.0), (426.0, 429.0)],
            'Bowo': [(178.0, 181.0), (215.0, 217.0), (259.0, 262.0)],
            'Klufy': [(204.0, 208.0), (225.0, 227.0), (286.0, 288.0)]
        },
        'simpel': {
            'Viro': [(11.0, 13.0), (14.0, 16.0), (426.0, 429.0)],
            'Bowo': [(178.0, 181.0), (214.0, 217.0), (259.0, 262.0)],
            'Klufy': [(204.0, 207.0), (224.0, 227.0), (286.0, 288.0)]
        }
    },
    'piraat': {
        'complex': {
            'Wefu': [(36.0, 40.0), (149.0, 151.0), (190.0, 193.0)],
            'Bripa': [(49.0, 52.0), (176.0, 179.0), (321.0, 323.0)],
            'Nopo': [(89.0, 92.0), (366.0, 369.0), (400.0, 403.0)]
        },
        'simpel': {
            'Wefu': [(34.0, 37.0), (146.0, 148.0), (187.0, 189.0)],
            'Bripa': [(46.0, 48.0), (174.0, 176.0), (319.0, 321.0)],
            'Nopo': [(87.0, 90.0), (364.0, 365.0), (397.0, 399.0)]
        }
    }
}


def get_raw_fixations(df_window):
    """提取窗口内独立 Fixation 事件（>= 100ms）"""
    fix_df = df_window[(df_window["Eye movement type"] == "Fixation") & (df_window["Gaze event duration"] >= 100)]
    if fix_df.empty: return []

    raw_fix = fix_df.groupby("Eye movement type index").first().reset_index()
    results = []
    for _, row in raw_fix.iterrows():
        results.append({
            "Fixation_Index": row["Eye movement type index"],
            "Timestamp": row["Recording timestamp"],
            "Fix_X": row["Fixation point X"],
            "Fix_Y": row["Fixation point Y"],
            "Duration": row["Gaze event duration"]
        })
    return results


def main():
    input_path = OUTPUTS_DIR + '/gaze_learn_processing/recordings_with_scores_idt.parquet'
    output_dir = OUTPUTS_DIR + '/gaze_learn_processing/fix_locations_idt/'

    # os.makedirs(
    #     output_dir,
    #     exist_ok=True
    # )

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # --- 设定不同的 Buffer (秒) ---
    BUFFER_LIST = [1.0]

    df_all = pd.read_parquet(input_path)
    unique_files = df_all['File_name'].unique()

    for buffer_s in BUFFER_LIST:
        print(f"\n⏳ 正在处理 Buffer: {buffer_s}s ...")
        all_fixations = []

        for i, fname in enumerate(unique_files):
            df_file = df_all[df_all['File_name'] == fname]
            story_key = df_file['Story'].iloc[0].lower()
            condition_key = df_file['Condition'].iloc[0].lower()

            if 'Video_Start_TS' in df_file.columns:
                v_start_ts = df_file['Video_Start_TS'].iloc[0]
            else:
                v_start_row = df_file[df_file['Event'] == 'VideoStimulusStart']
                v_start_ts = v_start_row['Recording timestamp'].iloc[0] if not v_start_row.empty else None

            if v_start_ts is not None and story_key in GESTURE_TIMESTAMPS:
                if condition_key in GESTURE_TIMESTAMPS[story_key]:
                    current_timestamps = GESTURE_TIMESTAMPS[story_key][condition_key]

                    for word, time_pairs in current_timestamps.items():
                        for idx, (rel_start, rel_end) in enumerate(time_pairs):
                            # 应用 Buffer
                            t1 = v_start_ts + (rel_start - buffer_s) * 1000000
                            t2 = v_start_ts + (rel_end + buffer_s) * 1000000

                            df_window = df_file[(df_file['Recording timestamp'] >= t1) &
                                                (df_file['Recording timestamp'] <= t2)]

                            fixation_list = get_raw_fixations(df_window)
                            for fix in fixation_list:
                                all_fixations.append({
                                    "File_name": fname,
                                    "Participant": df_file['Participant'].iloc[0],
                                    "Story": story_key,
                                    "Condition": condition_key,
                                    "Word": word,
                                    "Occurrence": idx + 1,
                                    "Buffer_S": buffer_s,
                                    **fix
                                })

        # 每个 Buffer 保存为一个独立文件
        df_output = pd.DataFrame(all_fixations)
        save_path = os.path.join(output_dir, f'fix_locations_buffer_{buffer_s}.csv')
        df_output.to_csv(save_path, index=False)
        print(f"✅ 保存完成: {save_path} (共 {len(df_output)} 行)")


if __name__ == '__main__':
    main()