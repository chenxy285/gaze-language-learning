import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
import pandas as pd
import cv2
import os
import random
from pathlib import Path

# --- 路径配置 (请根据你的实际路径微调) ---
HAAR_RESULT_CSV = OUTPUTS_DIR + '/AOI_analysis/mapping/fix_aoi_mapping_buffer_0.5.csv'
SAPIENS_VIS_ROOT = Path(THESIS_DIR + '/sapiens/output/pose/sapiens_0.3b')
CHECK_OUTPUT_DIR = OUTPUTS_DIR + '/AOI_analysis/mapping/haar_visual_checks/'


def verify_haar_cases(n_cases=10):
    os.makedirs(CHECK_OUTPUT_DIR, exist_ok=True)

    # 1. 读取分析结果
    df = pd.read_csv(HAAR_RESULT_CSV)

    # 2. 筛选出非 Background 的案例 (我们主要想看命中的对不对)
    hits = df[df['HAAR_Label'] != 'Background'].copy()

    if len(hits) < n_cases:
        n_cases = len(hits)

    # 3. 随机抽取样本
    sample_cases = hits.sample(n_cases)

    print(f"🧐 开始验证 {n_cases} 个案例...")

    for i, (_, row) in enumerate(sample_cases.iterrows()):
        # 构建对应的 BBox 预览图路径
        # 路径示例: buffer_0.5/stad_complex/bboxes/stad_simpel_Smusi_occ1_000121.jpg
        buffer_folder = f"buffer_{row['Buffer_S']}"
        story_cond = f"{row['Story']}_{row['Condition']}"

        # 还原文件名 (根据你提取帧时的命名逻辑)
        frame_str = str(int(row['Aligned_Frame_ID'])).zfill(6)
        img_name = f"{row['Story']}_{row['Condition']}_{row['Word']}_occ{row['Occurrence']}_{frame_str}.jpg"

        img_path = SAPIENS_VIS_ROOT / buffer_folder / story_cond / "bboxes" / img_name

        if not img_path.exists():
            print(f"⚠️ 找不到图像: {img_path}")
            continue

        # 4. 读取图像并绘制眼动点
        img = cv2.imread(str(img_path))
        gx, gy = int(row['Fix_X']), int(row['Fix_Y'])

        # 画一个亮红色的圆圈表示眼动点 (Fixation)
        cv2.circle(img, (gx, gy), 10, (0, 0, 255), -1)  # 实心圆
        cv2.circle(img, (gx, gy), 12, (255, 255, 255), 2)  # 白色外边框增加对比度

        # 在图上写上 Label 信息
        info_text = f"Label: {row['HAAR_Label']} | Group: {row['HAAR_Target_Group']}"
        cv2.putText(img, info_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(img, f"File: {row['File_name']}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # 5. 保存结果
        save_name = f"check_{i}_{row['HAAR_Label']}_{img_name}"
        cv2.imwrite(os.path.join(CHECK_OUTPUT_DIR, save_name), img)
        print(f"✅ 已生成验证图: {save_name}")


if __name__ == '__main__':
    verify_haar_cases(15)  # 抽 15 个看看