# import pandas as pd
# import numpy as np
# import os
# import re
# import glob
# from pathlib import Path
#
# # ==========================================
# # 1. 路径与全局配置
# # ==========================================
# FIX_LOC_DIR = '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/fix_locations/'
# SAPIENS_ROOT = Path('/Users/chenxinyu/Documents/Leuven/MAI/thesis/sapiens/output/pose/sapiens_0.3b')
# TS_MAPPING_OUTPUT_DIR = '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/time_series_analysis/sequences/'
#
# FPS = 29.97002997002997
# FRAME_STRIDE = 1
#
# # ==========================================
# # 2. 辅助函数
# # ==========================================
# def get_aligned_frame_id(timestamp, video_start_ts, fps=FPS, stride=FRAME_STRIDE):
#     delta_s = (timestamp - video_start_ts) / 1000000.0
#     abs_f_id = int(delta_s * fps)
#     return (abs_f_id // stride) * stride
#
# def check_gaze_hit_hand(gx, gy, bboxes_at_frame):
#     hands = bboxes_at_frame[bboxes_at_frame['part_name'].isin(['left_hand', 'right_hand'])]
#     for _, b in hands.iterrows():
#         if b['x1'] <= gx <= b['x2'] and b['y1'] <= gy <= b['y2']:
#             return True
#     return False
#
# # ==========================================
# # 3. 主程序
# # ==========================================
# def main():
#     os.makedirs(TS_MAPPING_OUTPUT_DIR, exist_ok=True)
#     fix_files = glob.glob(os.path.join(FIX_LOC_DIR, "fix_locations_buffer_*.csv"))
#
#     raw_path = '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/recordings_with_scores.parquet'
#     df_raw = pd.read_parquet(raw_path, columns=['File_name', 'Video_Start_TS']).drop_duplicates()
#     v_start_map = df_raw.set_index('File_name')['Video_Start_TS'].to_dict()
#
#     for fix_path in fix_files:
#         buffer_s_str = re.search(r'buffer_(.*)\.csv', os.path.basename(fix_path)).group(1)
#         print(f"\n🔄 构建序列: {os.path.basename(fix_path)}")
#         df_fix = pd.read_csv(fix_path)
#         all_sequences_records = []
#
#         grouped = df_fix.groupby(['File_name', 'Word', 'Occurrence'])
#
#         for (fname, word, occurrence), group in grouped:
#             v_start = v_start_map.get(fname)
#             if v_start is None: continue
#
#             story = group['Story'].iloc[0]
#             condition = group['Condition'].iloc[0]
#             buffer_s = float(group['Buffer_S'].iloc[0])
#
#             story_folder = f"{story}_{condition}"
#             bbox_csv = SAPIENS_ROOT / f"buffer_{buffer_s}" / story_folder / "bboxes" / f"{story_folder}_bboxes.csv"
#             if not bbox_csv.exists(): continue
#
#             df_bbox_all = pd.read_csv(bbox_csv)
#             occ_keyword = f"{story_folder}_{word}_occ{occurrence}_"
#             df_bbox_occ = df_bbox_all[df_bbox_all['filename'].str.contains(occ_keyword, na=False)].copy()
#
#             if df_bbox_occ.empty: continue
#
#             df_bbox_occ['video_f_id'] = df_bbox_occ['filename'].apply(
#                 lambda x: int(re.search(r'_(\d{6})\.jpg', x).group(1))
#             )
#
#             min_f_global = df_bbox_occ['video_f_id'].min()
#             max_f_global = df_bbox_occ['video_f_id'].max()
#             total_frames = max_f_global - min_f_global + 1
#             if total_frames <= 5: continue
#
#             # 构建信号流
#             gesture_seq = np.zeros(total_frames, dtype=int)
#             buffer_frames = int(buffer_s * FPS)
#             gesture_seq[max(0, buffer_frames) : min(total_frames - buffer_frames, total_frames)] = 1
#
#             gaze_seq = np.zeros(total_frames, dtype=int)
#             bbox_dict = {f_id: frame_data for f_id, frame_data in df_bbox_occ.groupby(df_bbox_occ['video_f_id'] - min_f_global)}
#
#             for _, row in group.iterrows():
#                 s_f = get_aligned_frame_id(row['Timestamp'], v_start, FPS) - min_f_global
#                 e_f = get_aligned_frame_id(row['Timestamp'] + row['Duration'] * 1000, v_start, FPS) - min_f_global
#                 for f_id in range(max(0, s_f), min(total_frames, e_f + 1)):
#                     if f_id in bbox_dict and check_gaze_hit_hand(row['Fix_X'], row['Fix_Y'], bbox_dict[f_id]):
#                         gaze_seq[f_id] = 1
#
#             # 🌟 校验逻辑：确保所有序列长度完全一致
#             assert len(gesture_seq) == total_frames, f"Gesture length mismatch! Expected {total_frames}, got {len(gesture_seq)}"
#             assert len(gaze_seq) == total_frames, f"Gaze length mismatch! Expected {total_frames}, got {len(gaze_seq)}"
#
#             all_sequences_records.append({
#                 'File_name': fname, 'Word': word, 'Occurrence': occurrence, 'Total_Frames': total_frames,
#                 'Gesture_Sequence': ",".join(gesture_seq.astype(str)),
#                 'Gaze_Sequence': ",".join(gaze_seq.astype(str))
#             })
#
#         if all_sequences_records:
#             pd.DataFrame(all_sequences_records).to_csv(
#                 os.path.join(TS_MAPPING_OUTPUT_DIR, f"time_series_vectors_buffer_{buffer_s_str}.csv"), index=False
#             )
#             print(f"✅ 完成! 样本量: {len(all_sequences_records)}")
#
# if __name__ == '__main__':
#     main()

import pandas as pd
import numpy as np
import os
import re
import glob
from pathlib import Path

# ==========================================
# 1. 路径与全局配置
# ==========================================
FIX_LOC_DIR = '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/fix_locations_idt/'
SAPIENS_ROOT = Path('/Users/chenxinyu/Documents/Leuven/MAI/thesis/sapiens/output/pose/sapiens_0.3b')
TS_MAPPING_OUTPUT_DIR = '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/time_series_analysis/sequences_idt/'
RAW_PATH = '/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/recordings_with_scores_idt.parquet'

FPS = 29.97002997002997
FRAME_STRIDE = 1

# 实验设计全集配置 [cite: 14, 15]
STORY_WORD_MAP = {
    'stad': ['Smusi', 'Naja', 'Jota'],
    'kasteel': ['Viro', 'Bowo', 'Klufy'],
    'piraat': ['Wefu', 'Bripa', 'Nopo']
}


# ==========================================
# 2. 辅助函数
# ==========================================
def get_aligned_frame_id(timestamp, video_start_ts, fps=FPS, stride=FRAME_STRIDE):
    delta_s = (timestamp - video_start_ts) / 1000000.0
    abs_f_id = int(delta_s * fps)
    return (abs_f_id // stride) * stride


def check_gaze_hit_hand(gx, gy, bboxes_at_frame):
    hands = bboxes_at_frame[bboxes_at_frame['part_name'].isin(['left_hand', 'right_hand'])]
    for _, b in hands.iterrows():
        if b['x1'] <= gx <= b['x2'] and b['y1'] <= gy <= b['y2']:
            return True
    return False


# ==========================================
# 3. 主程序
# ==========================================
def main():
    os.makedirs(TS_MAPPING_OUTPUT_DIR, exist_ok=True)

    # 1. 加载全量文件列表 (上帝视角全集)
    df_raw = pd.read_parquet(RAW_PATH, columns=['File_name', 'Video_Start_TS', 'Story', 'Condition']).drop_duplicates()
    v_start_map = df_raw.set_index('File_name')['Video_Start_TS'].to_dict()

    fix_files = glob.glob(os.path.join(FIX_LOC_DIR, "fix_locations_buffer_*.csv"))

    for fix_path in fix_files:
        buffer_s_str = re.search(r'buffer_(.*)\.csv', os.path.basename(fix_path)).group(1)
        buffer_s = float(buffer_s_str)
        print(f"\n🔄 构建序列 (含缺失样本补全): {os.path.basename(fix_path)}")

        df_fix = pd.read_csv(fix_path)
        all_sequences_records = []

        # 2. 遍历全量文件 (120个)
        for _, row_meta in df_raw.iterrows():
            fname = row_meta['File_name']
            story = row_meta['Story']
            condition = row_meta['Condition']
            v_start = v_start_map.get(fname)

            if v_start is None: continue

            # 3. 遍历实验设计的 Word 和 Occurrence (3x3=9)
            words = STORY_WORD_MAP.get(story.lower(), [])
            for word in words:
                for occ in [1, 2, 3]:

                    # 定义路径 (保持原始大小写用于路径匹配) [cite: 39]
                    story_folder = f"{story}_{condition}"
                    bbox_csv = SAPIENS_ROOT / f"buffer_{buffer_s}" / story_folder / "bboxes" / f"{story_folder}_bboxes.csv"

                    if not bbox_csv.exists():
                        continue

                    # 读取该样本对应的 BBox 数据
                    df_bbox_all = pd.read_csv(bbox_csv)
                    occ_keyword = f"{story_folder}_{word}_occ{occ}_"
                    df_bbox_occ = df_bbox_all[df_bbox_all['filename'].str.contains(occ_keyword, na=False)].copy()

                    if df_bbox_occ.empty:
                        continue

                    df_bbox_occ['video_f_id'] = df_bbox_occ['filename'].apply(
                        lambda x: int(re.search(r'_(\d{6})\.jpg', x).group(1))
                    )

                    min_f_global = df_bbox_occ['video_f_id'].min()
                    max_f_global = df_bbox_occ['video_f_id'].max()
                    total_frames = max_f_global - min_f_global + 1

                    # 初始化全 0 序列 [cite: 27, 28]
                    gesture_seq = np.zeros(total_frames, dtype=int)
                    gaze_seq = np.zeros(total_frames, dtype=int)

                    # 填充 Gesture 序列 (基于 Buffer)
                    buffer_frames = int(buffer_s * FPS)
                    gesture_seq[max(0, buffer_frames): min(total_frames - buffer_frames, total_frames)] = 1

                    # 4. 获取该样本的实际 Fixation 数据 (如果存在)
                    group = df_fix[(df_fix['File_name'] == fname) &
                                   (df_fix['Word'] == word) &
                                   (df_fix['Occurrence'] == occ)]

                    # 如果有数据，则计算 gaze_seq；如果没有数据，gaze_seq 保持全 0
                    if not group.empty:
                        bbox_dict = {f_id: frame_data for f_id, frame_data in
                                     df_bbox_occ.groupby(df_bbox_occ['video_f_id'] - min_f_global)}
                        for _, row in group.iterrows():
                            s_f = get_aligned_frame_id(row['Timestamp'], v_start, FPS) - min_f_global
                            e_f = get_aligned_frame_id(row['Timestamp'] + row['Duration'] * 1000, v_start,
                                                       FPS) - min_f_global
                            for f_id in range(max(0, s_f), min(total_frames, e_f + 1)):
                                if f_id in bbox_dict and check_gaze_hit_hand(row['Fix_X'], row['Fix_Y'],
                                                                             bbox_dict[f_id]):
                                    gaze_seq[f_id] = 1

                    all_sequences_records.append({
                        'File_name': fname, 'Word': word, 'Occurrence': occ, 'Total_Frames': total_frames,
                        'Gesture_Sequence': ",".join(gesture_seq.astype(str)),
                        'Gaze_Sequence': ",".join(gaze_seq.astype(str))
                    })

        if all_sequences_records:
            output_file = os.path.join(TS_MAPPING_OUTPUT_DIR, f"time_series_vectors_buffer_{buffer_s_str}.csv")
            pd.DataFrame(all_sequences_records).to_csv(output_file, index=False)
            print(f"✅ 完成! 最终样本量: {len(all_sequences_records)}")


if __name__ == '__main__':
    main()