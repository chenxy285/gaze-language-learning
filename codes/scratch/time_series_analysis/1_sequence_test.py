import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
import pandas as pd
import os
import re
import glob
from pathlib import Path

# ==========================================
# 1. 路径配置 (请修改为你的实际路径)
# ==========================================
SAPIENS_ROOT = Path(THESIS_DIR + '/sapiens/output/pose/sapiens_0.3b')
TS_MAPPING_OUTPUT_DIR = OUTPUTS_DIR + '/time_series_analysis/sequences/'
RAW_PATH = OUTPUTS_DIR + '/gaze_learn_processing/recordings_with_scores.parquet'


def simple_print_check():
    # 提取 Story 和 Condition 映射
    df_raw = pd.read_parquet(RAW_PATH, columns=['File_name', 'Story', 'Condition']).drop_duplicates()
    meta_map = df_raw.set_index('File_name').to_dict('index')

    seq_files = glob.glob(os.path.join(TS_MAPPING_OUTPUT_DIR, "time_series_vectors_buffer_*.csv"))
    if not seq_files:
        print("未找到文件！")
        return

    # 为了演示，只取第一个生成的 CSV 文件进行打印检查
    seq_file = seq_files[0]
    buffer_s_str = re.search(r'buffer_(.*)\.csv', os.path.basename(seq_file)).group(1)

    print(f"--- 开始快速打印比对: {os.path.basename(seq_file)} ---")
    print(f"{'文件名 - 单词 (次)':<35} | {'CSV记录Total_Frames':<20} | {'BBox文件实际帧数':<20}")
    print("-" * 80)

    df_seq = pd.read_csv(seq_file)
    bbox_cache = {}

    # 遍历 CSV 中的前 50 行（避免打印太多刷屏，你可以去掉 [:50] 看全部）
    for _, row in df_seq[:50].iterrows():
        fname = row['File_name']
        word = row['Word']
        occ = row['Occurrence']
        recorded_frames = row['Total_Frames']

        if fname not in meta_map:
            continue

        story = meta_map[fname]['Story']
        condition = meta_map[fname]['Condition']
        story_folder = f"{story}_{condition}"

        bbox_csv_path = SAPIENS_ROOT / f"buffer_{buffer_s_str}" / story_folder / "bboxes" / f"{story_folder}_bboxes.csv"

        if bbox_csv_path.exists():
            if bbox_csv_path not in bbox_cache:
                bbox_cache[bbox_csv_path] = pd.read_csv(bbox_csv_path)

            df_bbox_all = bbox_cache[bbox_csv_path]
            occ_keyword = f"{story_folder}_{word}_occ{occ}_"
            df_bbox_occ = df_bbox_all[df_bbox_all['filename'].str.contains(occ_keyword, na=False, case=False)]

            # 计算实际帧数
            if not df_bbox_occ.empty:
                video_f_ids = df_bbox_occ['filename'].apply(lambda x: int(re.search(r'_(\d{6})\.jpg', x).group(1)))
                real_total_frames = video_f_ids.max() - video_f_ids.min() + 1
            else:
                real_total_frames = "无数据"
        else:
            real_total_frames = "文件缺失"

        # 格式化打印
        name_str = f"{fname} - {word} ({occ})"
        print(f"{name_str:<35} | {recorded_frames:<20} | {real_total_frames:<20}")


if __name__ == '__main__':
    simple_print_check()