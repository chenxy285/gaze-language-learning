
# This file is to check:
# whether the cases in recording files can match with the cases in learning data.
# particiapant - video mapping
# recoding intervals of Tobii

from pathlib import Path
import pandas as pd
import glob
import os

# 1. check unique cases in recording files ----------------------------------------------

gaze_data_folder = Path('/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/gaze_cleaned')
gaze_files = sorted(gaze_data_folder.rglob("*.parquet"))

print(f"Checking folder，found {len(gaze_files)} parquet files...")

li = []
for f in gaze_files:
    df = pd.read_parquet(f)
    df_names = df[['Participant name','Timeline name','Recording date']].copy()
    df_names['Source_File'] = f.name
    li.append(df_names)

df_all = pd.concat(li)
df_all['Source_File'] = df_all['Source_File'].str.extract(r'(Recording\d+)')

# Group by core identifiers
file_groups = df_all.groupby(['Participant name','Timeline name','Recording date'])['Source_File'].unique()

anomaly_count = 0
for (p, t, d), files in file_groups.items():
    file_list = list(files)
    count = len(file_list)
    if count != 2:
        anomaly_count += 1
        print(f"\n⚠️ ANOMALY: Found {count} file(s) for this pair (Expected 2)")
        print(f"   Participant: {p} | Timeline: {t} | Date: {d}")

if anomaly_count == 0:
    print("✅ Success: All identified pairs have exactly 2 recording files.")
else:
    print(f"\nTotal anomalies found: {anomaly_count}")

# 生成 df_unique (原始名称)
df_unique = df_all.groupby(['Participant name', 'Timeline name', 'Recording date'])['Source_File'].agg(
    [('Source_File', lambda x: ', '.join(x.unique())), ('File_Count', 'nunique')]
).reset_index()

# Formatting
df_unique[['Story','Condition']] = df_unique['Timeline name'].str.split('_', expand=True)
pattern = r'(\D*)(\d+)_(.*)'
df_unique['Participant'] = df_unique['Participant name'].str.replace(pattern, r'\3\2', regex=True)
df_unique.rename(columns={'Recording date':'Recording_date'}, inplace=True)
df_unique['Story'] = df_unique['Story'].str.lower()
df_unique['Recording_date'] = pd.to_datetime(df_unique['Recording_date']).dt.strftime('%Y-%m-%d')

# --- 保存原始 recording_unique.csv ---
df_unique.to_csv('/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/data_check/'
                 'recording_unique.csv', index=False)


# 2. Match with Learning Data -----------------------------------------------------------

# import learning data
df_learn = pd.read_excel('/Users/chenxinyu/Documents/Leuven/MAI/thesis/data/learning_data.xlsx',
                         sheet_name='Combined Eyetracking')

df_learn.rename(columns={'Datum':'Recording_date',
                         'Verhaal':'Story',
                         'Conditie':'Condition',
                         'Geboortedatum':'Date_of_birth',
                         'Participant ':'Participant'},
                inplace=True)

cols_to_fix = ['Participant', 'Recording_date', 'Story','Condition', 'Date_of_birth']
for col in cols_to_fix:
    df_learn[col] = df_learn[col].astype(str).str.strip()

df_learn['Recording_date'] = pd.to_datetime(df_learn['Recording_date']).dt.strftime('%Y-%m-%d')

# 执行 Match
df_merged = pd.merge(df_learn, df_unique,
                     on=['Participant', 'Recording_date', 'Story', 'Condition'],
                     how='outer',
                     indicator=True)

# --- 筛选出只有匹配成功的样本 (MATCHED ONLY) 用于后续统计 ---
df_matched = df_merged[df_merged['_merge'] == 'both'].copy()

# 保存原始名称的 learn_record_match.csv
df_merged.to_csv('/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/data_check/'
                 'learn_record_match.csv', index=False)


# 3. Statistics based on MATCHED cases -------------------------------------------------

# --- 统计 A: video_participant_numbers.csv (只针对匹配成功的) ---
story_summary = df_matched.groupby(['Story', 'Condition'])['Participant'].agg(
    [
        ('Participant_List', lambda x: ', '.join(sorted(x.unique()))),
        ('Total_Participants', 'nunique')
    ]
).reset_index()

print("\n--- Summary by Story + Condition (Matched) ---")
print(story_summary)
story_summary.to_csv('/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/data_check/'
                     'video_participant_numbers.csv', index=False)

# --- 统计 B: participant_video_numbers.csv (只针对匹配成功的) ---
df_matched['Story_Cond_Pair'] = df_matched['Story'] + "_" + df_matched['Condition']
participant_summary = df_matched.groupby('Participant')['Story_Cond_Pair'].agg(
    [
        ('Experiment_Pairs', lambda x: ', '.join(sorted(x.unique()))),
        ('Total_Experiments', 'count')
    ]
).reset_index()

print("\n--- Summary by Participant (Matched) ---")
print(participant_summary)
participant_summary.to_csv('/Users/chenxinyu/Documents/Leuven/MAI/thesis/thesis_codes/outputs/gaze_learn_processing/data_check/'
                           'participant_video_numbers.csv', index=False)

print('-'*50)
print("✅ 所有文件已保存。统计结果仅包含成功匹配的数据。")



# 4. Timestamp intervals in recording files -------------------------------------------------

print ('-'*50)

original_data_folder = Path('/Users/chenxinyu/Documents/Leuven/MAI/thesis/data/Raw data final - gaze/Data export - Masterproef_Logopedie')
# 指向你清洗后的数据文件夹
all_files = sorted(glob.glob(os.path.join(original_data_folder, "*.xlsx")))

if not all_files:
    print("❌ 未找到文件，请检查路径。")
else:
    # 读取第一个文件作为样本
    test_file = all_files[0]
    # df = pd.read_parquet(test_file)
    df = pd.read_excel(test_file)

    # 计算时间戳差值 (diff)
    # Recording timestamp 通常是毫秒(ms) 或 微秒(us)，取决于你的导出设置
    intervals = df['Recording timestamp'].diff().dropna()

    mean_interval = intervals.mean()
    median_interval = intervals.median()
    mode_interval = intervals.mode()[0]

    print(f"📄 检查文件: {os.path.basename(test_file)}")
    print(f"⏱️ 平均间隔 (Mean Interval): {mean_interval:.2f} units")
    print(f"⏱️ 中位数间隔 (Median Interval): {median_interval:.2f} units")
    print(f"⏱️ 出现最多的间隔 (Mode Interval): {mode_interval:.2f} units")

    # 如果单位是毫秒(ms)，计算 Hz
    if mean_interval > 0:
        hz = 1000 / mean_interval
        print(f"📡 推测采样率 (Sampling Rate): ~{hz:.1f} Hz")