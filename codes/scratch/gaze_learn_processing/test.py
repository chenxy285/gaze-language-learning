# import pandas as pd
# import glob
# import os
#
# # ----- 1. Import Learning Data & Prepare Scores -------
# df_learn = pd.read_excel(THESIS_DIR + '/data/learning_data.xlsx',
#                          sheet_name='Combined Eyetracking')
#
# df_learn.rename(columns={'Datum':'Recording_date', 'Verhaal':'Story', 'Conditie':'Condition',
#                          'Geboortedatum':'Date_of_birth', 'Participant ':'Participant'}, inplace=True)
#
# # 核心清洗：强制转小写并去空格，确保匹配成功
# for col in ['Participant', 'Story', 'Condition']:
#     df_learn[col] = df_learn[col].astype(str).str.strip().str.lower()
# df_learn['Recording_date'] = pd.to_datetime(df_learn['Recording_date']).dt.normalize()
#
# # 分离出 Score 1 和 Score 2 的列名
# # 假设你的列名包含 "score 1.1" 或 "score 2.1" 这种特征
# score1_cols = [c for c in df_learn.columns if '1.' in c and 'verbale' in c.lower()]
# score2_cols = [c for c in df_learn.columns if '2.' in c and 'verbale' in c.lower()]
# # 加上总分列
# score1_cols += [c for c in df_learn.columns if 'total' in c.lower() and '1' in c]
# score2_cols += [c for c in df_learn.columns if 'total' in c.lower() and '2' in c]
#
# identifiers = ['Participant', 'Condition', 'Story', 'Recording_date']
#
# # --- 2. Combine and Clean Recording Files ---
# record_folder = OUTPUTS_DIR + '/eye_gaze/cleaned'
# all_files = glob.glob(os.path.join(record_folder, "*.parquet"))
#
# li = []
# for filename in all_files:
#     df = pd.read_parquet(filename)
#     df['File_name'] = os.path.basename(filename)
#     li.append(df)
# df_records = pd.concat(li, axis=0, ignore_index=True)
#
# # 格式化 Records 的标识符
# df_records[['Story','Condition']] = df_records['Timeline name'].str.split('_', expand=True)[[0,1]]
# pattern = r'(\D*)(\d+)_(.*)'
# df_records['Participant'] = df_records['Participant name'].str.replace(pattern, r'\3\2', regex=True)
# df_records.rename(columns={'Recording date':'Recording_date'}, inplace=True)
#
# # 核心清洗：Records 端也要完全一致
# for col in ['Participant', 'Story', 'Condition']:
#     df_records[col] = df_records[col].astype(str).str.strip().str.lower()
# df_records['Recording_date'] = pd.to_datetime(df_records['Recording_date']).dt.normalize()
#
# # --- 3. Determine Session Order (1 or 2) ---
# # 计算每个组的文件数，只保留 2 个文件的
# group_counts = df_records.groupby(identifiers)['File_name'].transform('nunique')
# df_valid_records = df_records[group_counts == 2].copy()
#
# # 确定每个文件的先后顺序
# file_times = df_valid_records.groupby(identifiers + ['File_name'])['Recording timestamp'].min().reset_index()
# file_times = file_times.sort_values(identifiers + ['Recording timestamp'])
# file_times['Session_order'] = file_times.groupby(identifiers).cumcount() + 1
#
# # 把 Session_order 合并回大表
# df_valid_records = pd.merge(df_valid_records, file_times[identifiers + ['File_name', 'Session_order']], on=identifiers + ['File_name'])
#
# # --- 4. Distribute Scores into Recording Rows ---
#
# # 方案：将 Score 表拆成两部分，一部分带 Score1 标为 Session 1，另一部分带 Score2 标为 Session 2
# df_s1 = df_learn[identifiers + score1_cols].copy()
# df_s1['Session_order'] = 1
# # 重命名列名，去掉 "1.1" 这种后缀，统一成 "score_val" 方便合并
# df_s1.columns = [c.replace('1', '').strip() if any(x in c for x in ['1.', 'score 1']) else c for c in df_s1.columns]
#
# df_s2 = df_learn[identifiers + score2_cols].copy()
# df_s2['Session_order'] = 2
# df_s2.columns = [c.replace('2', '').strip() if any(x in c for x in ['2.', 'score 2']) else c for c in df_s2.columns]
#
# # 合并成一个 Long Format 的 Score 表
# df_score_long = pd.concat([df_s1, df_s2], axis=0)
#
# # --- 5. Final Merge: 把 Score 贴进每一行录制数据 ---
# df_final = pd.merge(df_valid_records, df_score_long, on=identifiers + ['Session_order'], how='inner')
#
# print(f"最终生成的总行数: {len(df_final)}")
# print(f"成功匹配的参与者数量: {df_final['Participant'].nunique()}")
# print(df_final.columns)
# print(df_final.head())
#
# df_final.to_csv(OUTPUTS_DIR + '/eye_gaze/'
#                 'recordings_with_scores.csv', index=False)


import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
from pathlib import Path
import pandas as pd

# =========================
# Path
# =========================

IDT_FOLDER = Path(
    THESIS_DIR + "/"
    "thesis_codes/outputs/gaze_learn_processing/gaze_idt"
)

FILE_NAME = "Masterproef_Logopedie Recording101_idt.parquet"

file_path = IDT_FOLDER / FILE_NAME


# =========================
# Read
# =========================

df = pd.read_parquet(file_path)

print("=" * 70)
print("File:", file_path.name)
print("Number of samples:", len(df))
print("=" * 70)


# =========================
# Extract IDT fixations
# =========================

fixations = (
    df[df["Eye movement type"] == "Fixation"]
    .groupby("Eye movement type index")
    .agg(
        Start_timestamp=("Recording timestamp", "min"),
        End_timestamp=("Recording timestamp", "max"),
        Duration_ms=("Gaze event duration", "first"),
        Fix_X=("Fixation point X", "first"),
        Fix_Y=("Fixation point Y", "first"),
        Num_samples=("Recording timestamp", "size"),
    )
    .reset_index()
    .rename(columns={
        "Eye movement type index": "Fixation_Index"
    })
)


# =========================
# Output
# =========================

print("\nIDT fixations:")
print(fixations.to_string(index=False))

print("\n" + "=" * 70)
print("Number of IDT fixations:", len(fixations))
print("=" * 70)

print("\nTop 20 longest IDT fixations:")

print(
    fixations
    .sort_values("Duration_ms", ascending=False)
    .head(20)
    .to_string(index=False)
)

from pathlib import Path
import pandas as pd

TOBII_FOLDER = Path(
    THESIS_DIR + "/"
    "thesis_codes/outputs/gaze_learn_processing/gaze_cleaned"
)

file_path = TOBII_FOLDER / "Masterproef_Logopedie Recording101_cleaned.parquet"

df = pd.read_parquet(file_path)

fixations = (
    df[df["Eye movement type"] == "Fixation"]
    .groupby("Eye movement type index")
    .agg(
        Start_timestamp=("Recording timestamp", "min"),
        End_timestamp=("Recording timestamp", "max"),
        Duration_ms=("Gaze event duration", "first"),
        Fix_X=("Fixation point X", "first"),
        Fix_Y=("Fixation point Y", "first"),
        Num_samples=("Recording timestamp", "size"),
    )
    .reset_index()
    .rename(columns={
        "Eye movement type index": "Fixation_Index"
    })
)

print("\nTop 20 longest Tobii fixations:")

print(
    fixations
    .sort_values("Duration_ms", ascending=False)
    .head(20)
    .to_string(index=False)
)