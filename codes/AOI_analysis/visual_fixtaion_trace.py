import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
import cv2
import pandas as pd
import numpy as np
import os
import re
from pathlib import Path

# --- 1. 路径配置 ---
MAPPING_CSV = OUTPUTS_DIR + '/AOI_analysis/mapping/fix_aoi_mapping_buffer_0.5.csv'
SAPIENS_ROOT = Path(THESIS_DIR + '/sapiens/output/pose/sapiens_0.3b')
FRAME_BASE_DIR = Path(THESIS_DIR + '/sapiens/input/gesture_frames/buffer_0.5')
OUTPUT_VIDEO_DIR = OUTPUTS_DIR + '/AOI_analysis/visual/fixation_trace/'

# --- 2. 目标选择 ---
TARGET_WORD = 'Viro'
TARGET_OCC = 3
TARGET_PARTICIPANT = 'ti12'


def main():
    os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)
    df_map = pd.read_csv(MAPPING_CSV)

    # 筛选特定参与者和单词的数据
    group = df_map[(df_map['Word'] == TARGET_WORD) &
                   (df_map['Occurrence'] == TARGET_OCC) &
                   (df_map['Participant'] == TARGET_PARTICIPANT)].sort_values('Timestamp')

    if group.empty:
        print("❌ 未找到匹配的数据。")
        return

    # 3. 动态加载对应的 BBox CSV
    story_folder = f"{group.iloc[0]['Story']}_{group.iloc[0]['Condition']}"
    bbox_csv_path = SAPIENS_ROOT / "buffer_0.5" / story_folder / "bboxes" / f"{story_folder}_bboxes.csv"

    print(f"📖 读取 BBox 数据: {bbox_csv_path.name}")
    df_bbox = pd.read_csv(bbox_csv_path)

    # 从 filename (如 ..._000346.jpg) 提取帧号
    df_bbox['video_f_id'] = df_bbox['filename'].apply(
        lambda x: int(re.search(r'(\d{6})\.jpg', x).group(1))
    )

    # 4. 准备写入视频
    video_writer = None
    history = []  # 存储注视点轨迹

    for _, row in group.iterrows():
        f_id = int(row['Aligned_Frame_ID'])

        # 匹配图片路径
        img_name = f"{story_folder}_{TARGET_WORD}_occ{TARGET_OCC}_{str(f_id).zfill(6)}.jpg"
        img_path = FRAME_BASE_DIR / story_folder / img_name

        frame = cv2.imread(str(img_path))
        if frame is None: continue

        if video_writer is None:
            h, w = frame.shape[:2]
            save_path = os.path.join(OUTPUT_VIDEO_DIR, f"{TARGET_PARTICIPANT}_{TARGET_WORD}_occ{TARGET_OCC}_viz.mp4")
            # 设为 10 FPS 方便肉眼观察
            video_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))

        # --- 绘制 BBox (蓝色) ---
        # 筛选当前帧的所有 BBox
        current_bboxes = df_bbox[df_bbox['video_f_id'] == f_id]
        for _, b in current_bboxes.iterrows():
            # 我们重点画出当前注视命中的部位，或者全部画出
            color = (255, 100, 0) if b['part_name'] in ['left_hand', 'right_hand'] else (200, 200, 200)
            cv2.rectangle(frame, (int(b['x1']), int(b['y1'])), (int(b['x2']), int(b['y2'])), color, 2)
            if b['part_name'] in ['left_hand', 'right_hand', 'head']:
                cv2.putText(frame, b['part_name'], (int(b['x1']), int(b['y1']) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # --- 绘制注视轨迹 (红色) ---
        curr_fix = (int(row['Fix_X']), int(row['Fix_Y']))
        history.append(curr_fix)
        if len(history) > 10: history.pop(0)

        for i in range(1, len(history)):
            cv2.line(frame, history[i - 1], history[i], (0, 0, 255), 2)

        cv2.circle(frame, curr_fix, 10, (0, 0, 255), -1)  # 实心红点
        cv2.circle(frame, curr_fix, 12, (255, 255, 255), 1)  # 白色描边

        # --- 绘制状态标签 ---
        cv2.putText(frame, f"Gaze Target: {row['HAAR_Label']}", (50, 60),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 0), 2)
        cv2.putText(frame, f"Participant: {TARGET_PARTICIPANT}", (50, 110),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

        video_writer.write(frame)

    if video_writer:
        video_writer.release()
        print(f"✨ 可视化视频已生成: {save_path}")


if __name__ == "__main__":
    main()