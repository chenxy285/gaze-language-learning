# This script is to map fixations onto AOI bboxes.
# Each fixation will be attached with a label (hand/head/body/background).

import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import os
import re
import glob
from pathlib import Path

# --- 路径与全局配置 ---
FIX_LOC_DIR = OUTPUTS_DIR + '/gaze_learn_processing/fix_locations_idt/'
SAPIENS_ROOT = Path(THESIS_DIR + '/sapiens/output/pose/sapiens_0.3b')
OUTPUT_DIR = OUTPUTS_DIR + '/AOI_analysis/mapping_idt/'

# 视频原始参数
FPS = 29.97002997002997
FRAME_STRIDE = 1
MAPPING_MODE = "majority" # "onset" or "majority"


def get_aligned_frame_id(timestamp, video_start_ts, fps, stride):
    """
    将眼动微秒时间戳转换为对齐 Stride 的视频帧号。
    """
    delta_s = (timestamp - video_start_ts) / 1000000.0
    abs_f_id = int(delta_s * fps)
    # 对齐逻辑：找到最接近且 <= abs_f_id 的采样点 (0, 3, 6...)
    aligned_f_id = (abs_f_id // stride) * stride
    return aligned_f_id


def classify_aoi(gx, gy, bboxes_at_frame):
    """
    优先级判定逻辑：
    1. Primary: Hands
    2. Secondary: Head > Body
    3. Off-target: Background
    """
    # 1. Primary Target: Hands
    hands = bboxes_at_frame[bboxes_at_frame['part_name'].isin(['left_hand', 'right_hand'])]
    for _, b in hands.iterrows():
        if b['x1'] <= gx <= b['x2'] and b['y1'] <= gy <= b['y2']:
            return "Hand", "Primary Target"

    # 2. Secondary Target: Head
    head = bboxes_at_frame[bboxes_at_frame['part_name'] == 'head']
    for _, b in head.iterrows():
        if b['x1'] <= gx <= b['x2'] and b['y1'] <= gy <= b['y2']:
            return "Head", "Secondary Target"

    # 3. Secondary Target: Body (Torso, Arms, Legs)
    body_parts = ['torso', 'left_arm', 'right_arm', 'left_leg', 'right_leg']
    body = bboxes_at_frame[bboxes_at_frame['part_name'].isin(body_parts)]
    for _, b in body.iterrows():
        if b['x1'] <= gx <= b['x2'] and b['y1'] <= gy <= b['y2']:
            return "Body", "Secondary Target"

    # 4. Off-target
    return "Background", "Off-target"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 获取所有 Fixation 汇总表 (例如 fix_locations_buffer_0.5.csv)
    fix_files = glob.glob(os.path.join(FIX_LOC_DIR, "fix_locations_buffer_*.csv"))

    # 加载原始大表以获取 Video_Start_TS 用于对齐
    raw_path = OUTPUTS_DIR + '/gaze_learn_processing/recordings_with_scores_idt.parquet'
    print("📖 正在读取原始数据以提取视频开始时间...")
    df_raw = pd.read_parquet(raw_path, columns=['File_name', 'Video_Start_TS']).drop_duplicates()
    v_start_map = df_raw.set_index('File_name')['Video_Start_TS'].to_dict()

    for fix_path in fix_files:
        print(f"\n🔄 处理注视点文件: {os.path.basename(fix_path)}")
        df_fix = pd.read_csv(fix_path)
        haar_results = []

        # 按文件分组处理，避免重复读取 BBox CSV
        for fname, group in df_fix.groupby('File_name'):
            print(f"   File_name: {fname}")
            print(f"   Fixations: {len(group)}")
            story = group['Story'].iloc[0]
            condition = group['Condition'].iloc[0]
            buffer_s = group['Buffer_S'].iloc[0]

            # 自动定位对应的 BBox CSV
            # 路径结构: sapiens_0.3b/buffer_0.5/stad_complex/bboxes/stad_complex_bboxes.csv
            story_folder = f"{story}_{condition}"
            bbox_csv = SAPIENS_ROOT / f"buffer_{buffer_s}" / story_folder / "bboxes" / f"{story_folder}_bboxes.csv"

            if not bbox_csv.exists():
                print(f"⚠️ 找不到 BBox 文件: {bbox_csv}")
                continue

            # 读取 BBox 并提取 video_f_id
            df_bbox = pd.read_csv(bbox_csv)
            # 文件名末尾是 000121.jpg 这种格式
            df_bbox['video_f_id'] = df_bbox['filename'].apply(
                lambda x: int(re.search(r'(\d{6})\.jpg', x).group(1))
            )

            v_start = v_start_map.get(fname)
            if v_start is None: continue

            # for _, row in group.iterrows():
            #     # 1. 计算对齐后的帧号
            #     target_f_id = get_aligned_frame_id(row['Timestamp'], v_start, FPS, FRAME_STRIDE)
            #
            #     # 2. 筛选该采样帧的 BBoxes
            #     bboxes_at_frame = df_bbox[df_bbox['video_f_id'] == target_f_id]
            #
            #     # 3. 判定 AOI
            #     label, target_group = classify_aoi(row['Fix_X'], row['Fix_Y'], bboxes_at_frame)
            #
            #     res = row.to_dict()
            #     res.update({
            #         'Aligned_Frame_ID': target_f_id,
            #         'HAAR_Label': label,
            #         'HAAR_Target_Group': target_group
            #     })
            #     haar_results.append(res)

            for _, row in group.iterrows():
                # 计算开始帧
                start_f_id = get_aligned_frame_id(row['Timestamp'], v_start, FPS, FRAME_STRIDE)

                if MAPPING_MODE == "onset":
                    # --- 模式 A: 只取起始帧 ---
                    target_frames = [start_f_id]
                else:
                    # --- 模式 B: 多数票制 (扫描整个持续时间) ---
                    # 计算结束时刻对应的帧号 (Duration单位是ms, 转成秒)
                    end_ts = row['Timestamp'] + (row['Duration'] * 1000)
                    end_f_id = get_aligned_frame_id(end_ts, v_start, FPS, FRAME_STRIDE)

                    # 生成该注视时间段内的所有有效帧 ID
                    # 注意：如果 end_f_id 和 start_f_id 一样，range 也会包含这一帧
                    target_frames = list(range(start_f_id, end_f_id + 1, FRAME_STRIDE))

                # 3. 判定 AOI (遍历 target_frames 进行投票)
                all_hits = []
                for f_id in target_frames:
                    bboxes_at_frame = df_bbox[df_bbox['video_f_id'] == f_id]
                    if bboxes_at_frame.empty:
                        continue
                    label, target_group = classify_aoi(row['Fix_X'], row['Fix_Y'], bboxes_at_frame)
                    all_hits.append((label, target_group))

                # 从所有帧的结果中选出出现次数最多的
                # 如果只有一帧 (onset模式)，结果就是那一帧
                from collections import Counter
                final_label, final_group = Counter(all_hits).most_common(1)[0][0]

                if len(all_hits) == 0:
                    final_label = "Missing"
                    final_group = "Missing"

                res = row.to_dict()
                res.update({
                    'Aligned_Frame_ID': start_f_id,  # 仍保留开始帧ID作为参考
                    'End_Frame_ID': target_frames[-1],  # 新增结束帧参考
                    'Sampled_Frames_Count': len(target_frames),
                    'HAAR_Label': final_label,
                    'HAAR_Target_Group': final_group
                })
                haar_results.append(res)
        print(f"   Total HAAR results: {len(haar_results)}")
        if haar_results:
            df_final = pd.DataFrame(haar_results)
            out_name = os.path.basename(fix_path).replace("fix_locations", "fix_aoi_mapping")
            df_final.to_csv(os.path.join(OUTPUT_DIR, out_name), index=False)
            print(f"✅ 成功生成: {out_name} (共 {len(df_final)} 行)")


if __name__ == '__main__':
    main()