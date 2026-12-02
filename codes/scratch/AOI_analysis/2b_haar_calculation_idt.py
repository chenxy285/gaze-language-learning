import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import numpy as np
import pandas as pd
import os

# ===============================
# 路径配置
# ===============================
BUFFER_S = 1.0

INPUT_FILE = OUTPUTS_DIR + f'/AOI_analysis/mapping_idt/fix_aoi_mapping_buffer_{BUFFER_S}.csv'
OUTPUT_FILE = OUTPUTS_DIR + f'/AOI_analysis/haar_idt/haar_summary_{BUFFER_S}.csv'

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

FULL_WINDOW_PATH = OUTPUTS_DIR + '/gaze_learn_processing/recordings_with_scores_idt.parquet'

# ===============================
# ⭐ Ground truth: gesture windows
# ===============================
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


def calculate_haar_metrics():

    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到输入文件: {INPUT_FILE}")
        return

    # ===============================
    # STEP 0：构造完整 window（真实 stimulus）
    # ===============================
    df_files = pd.read_parquet(FULL_WINDOW_PATH)

    for col in ['Participant', 'Story', 'Condition']:
        df_files[col] = df_files[col].astype(str).str.strip().str.lower()

    file_meta = df_files[['File_name', 'Participant', 'Story', 'Condition']].drop_duplicates()

    all_rows = []

    for _, row in file_meta.iterrows():
        fname = row['File_name']
        story = row['Story']
        condition = row['Condition']

        if story in GESTURE_TIMESTAMPS and condition in GESTURE_TIMESTAMPS[story]:
            word_dict = GESTURE_TIMESTAMPS[story][condition]

            for word, time_pairs in word_dict.items():
                for i in range(len(time_pairs)):
                    all_rows.append({
                        'File_name': fname,
                        'Participant': row['Participant'],
                        'Story': story,
                        'Condition': condition,
                        'Word': word,
                        'Occurrence': i + 1
                    })

    all_windows = pd.DataFrame(all_rows)

    print("\n=== TRUE WINDOW SPACE ===")
    print("Total windows:", len(all_windows))

    # ===============================
    # STEP 1：读取 AOI mapping
    # ===============================
    df = pd.read_csv(INPUT_FILE)

    for col in ['Participant', 'Story', 'Condition']:
        df[col] = df[col].astype(str).str.strip().str.lower()

    df['Word'] = df['Word'].astype(str).str.strip()

    # ===============================
    # STEP 2：计算有 fixation 的 HAAR
    # ===============================
    group_cols = [
        'File_name',
        'Participant', 'Story', 'Condition',
        'Word', 'Occurrence'
    ]

    grouped = df.groupby(group_cols)

    summary_results = []

    for names, group in grouped:
        total_fixations = len(group)
        total_duration = group['Duration'].sum()

        hand_group = group[group['HAAR_Label'] == 'Hand']
        head_group = group[group['HAAR_Label'] == 'Head']

        hand_hits = len(hand_group)
        head_hits = len(head_group)

        body_hits = len(group[group['HAAR_Label'] == 'Body'])
        bg_hits = len(group[group['HAAR_Label'] == 'Background'])

        hand_dwell = hand_group['Duration'].sum()
        head_dwell = head_group['Duration'].sum()

        summary_results.append({
            'File_name': names[0],
            'Participant': names[1],
            'Story': names[2],
            'Condition': names[3],
            'Word': names[4],
            'Occurrence': names[5],

            'Total_Fixation_Count': total_fixations,
            'Total_Dwell_Time': total_duration,

            'Hand_Hit_Rate': hand_hits / total_fixations if total_fixations else 0,
            'Hand_Dwell_Time': hand_dwell,
            'Hand_Dwell_Proportion': hand_dwell / total_duration if total_duration else 0,
            'Avg_Hand_Fix_Duration': hand_dwell / hand_hits if hand_hits else np.nan,

            'Head_Hit_Rate': head_hits / total_fixations if total_fixations else 0,
            'Head_Dwell_Time': head_dwell,
            'Head_Dwell_Proportion': head_dwell / total_duration if total_duration else 0,
            'Avg_Head_Fix_Duration': head_dwell / head_hits if head_hits else np.nan,

            'Human_Hit_Rate': (hand_hits + head_hits + body_hits) / total_fixations if total_fixations else 0,
            'Off_Target_Rate': bg_hits / total_fixations if total_fixations else 0
        })

    df_haar = pd.DataFrame(summary_results)

    print("\n=== WINDOWS WITH FIXATION ===")
    print("Count:", len(df_haar))

    # ===============================
    # STEP 3：merge → 补全
    # ===============================
    df_final = pd.merge(
        all_windows,
        df_haar,
        on=['File_name', 'Participant', 'Story', 'Condition', 'Word', 'Occurrence'],
        how='left'
    )

    print("\n=== AFTER MERGE ===")
    print("Total windows:", len(df_final))
    print("Missing (no fixation):", df_final['Total_Fixation_Count'].isna().sum())

    # ===============================
    # STEP 4：no-fixation → 0
    # ===============================
    fill_zero_cols = [
        'Total_Fixation_Count',
        'Total_Dwell_Time',
        'Hand_Hit_Rate',
        'Hand_Dwell_Time',
        'Hand_Dwell_Proportion',
        'Head_Hit_Rate',
        'Head_Dwell_Time',
        'Head_Dwell_Proportion',
        'Human_Hit_Rate',
        'Off_Target_Rate'
    ]

    for col in fill_zero_cols:
        if col in df_final.columns:
            df_final[col] = df_final[col].fillna(0)

    # Avg duration 保持 NaN

    # ===============================
    # STEP 5：保存
    # ===============================
    df_final = df_final.sort_values(by=['Participant', 'Story', 'Word', 'Occurrence'])
    df_final.to_csv(OUTPUT_FILE, index=False)

    print("\n✅ HAAR summary 完成（含 no-fixation=0）")
    print(f"📁 输出路径: {OUTPUT_FILE}")


if __name__ == '__main__':
    calculate_haar_metrics()