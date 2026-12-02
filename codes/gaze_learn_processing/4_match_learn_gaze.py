import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
import pandas as pd
import glob
import os
import re

# ----- 1. Import Learning Data & Prepare Scores -------
df_learn = pd.read_excel(THESIS_DIR + '/data/learning_data.xlsx',
                         sheet_name='Combined Eyetracking')

df_learn.rename(columns={'Datum':'Recording_date', 'Verhaal':'Story', 'Conditie':'Condition',
                         'Geboortedatum':'Date_of_birth', 'Participant ':'Participant'}, inplace=True)

# 核心清洗：强制转小写并去空格，确保匹配成功
for col in ['Participant', 'Story', 'Condition']:
    df_learn[col] = df_learn[col].astype(str).str.strip().str.lower()
df_learn['Recording_date'] = pd.to_datetime(df_learn['Recording_date']).dt.normalize()

# 分离出 Score 1 和 Score 2 的列名
# 假设你的列名包含 "score 1.1" 或 "score 2.1" 这种特征
score1_cols = [c for c in df_learn.columns if '1.' in c and 'verbale' in c.lower()]
score2_cols = [c for c in df_learn.columns if '2.' in c and 'verbale' in c.lower()]
# 加上总分列
score1_cols += [c for c in df_learn.columns if 'total' in c.lower() and '1' in c]
score2_cols += [c for c in df_learn.columns if 'total' in c.lower() and '2' in c]

# identifiers = ['Participant', 'Condition', 'Story', 'Recording_date']
identifiers = ['Participant', 'Condition', 'Story']

# --- 2. Combine and Clean Recording Files ---
record_folder = OUTPUTS_DIR + '/gaze_learn_processing/gaze_cleaned'
all_files = glob.glob(os.path.join(record_folder, "*.parquet"))

li = []
for filename in all_files:
    df = pd.read_parquet(filename)
    df['File_name'] = os.path.basename(filename)
    li.append(df)
df_records = pd.concat(li, axis=0, ignore_index=True)

# --- 添加统计：原始文件总数 ---
total_files_at_start = df_records['File_name'].nunique()

# 格式化 Records 的标识符
df_records[['Story','Condition']] = df_records['Timeline name'].str.split('_', expand=True)[[0,1]]
pattern = r'(\D*)(\d+)_(.*)'
df_records['Participant'] = df_records['Participant name'].str.replace(pattern, r'\3\2', regex=True)
df_records.rename(columns={'Recording date':'Recording_date'}, inplace=True)

# 核心清洗：Records 端也要完全一致
for col in ['Participant', 'Story', 'Condition']:
    df_records[col] = df_records[col].astype(str).str.strip().str.lower()
df_records['Recording_date'] = pd.to_datetime(df_records['Recording_date']).dt.normalize()

# --- 3. Determine Session Order (1 or 2) ---
# 计算每个组的文件数，只保留 2 个文件的
group_counts = df_records.groupby(identifiers)['File_name'].transform('nunique')
df_valid_records = df_records[group_counts == 2].copy()

# --- 添加统计：过滤后的合法组 ---
# 只有 2 个文件的实验组数量 (4维标识符)
unique_valid_groups_4d = df_valid_records.groupby(identifiers).ngroups
# 这些组涉及的文件总数
total_valid_files = df_valid_records['File_name'].nunique()

# 确定每个文件的先后顺序
file_times = df_valid_records.groupby(identifiers + ['File_name'])['Recording timestamp'].min().reset_index()
file_times = file_times.sort_values(identifiers + ['Recording timestamp'])
file_times['Session_order'] = file_times.groupby(identifiers).cumcount() + 1

# 把 Session_order 合并回大表
df_valid_records = pd.merge(df_valid_records, file_times[identifiers + ['File_name', 'Session_order']],
                            on=identifiers + ['File_name'])

# --- 4. Distribute Scores into Recording Rows ---

# 方案：将 Score 表拆成两部分，一部分带 Score1 标为 Session 1，另一部分带 Score2 标为 Session 2
df_s1 = df_learn[identifiers + score1_cols].copy()
df_s1['Session_order'] = 1
# 重命名列名，去掉 "1.1" 这种后缀，统一成 "score_val" 方便合并
# df_s1.columns = [c.replace('1', '').strip() if any(x in c for x in ['1.', 'score 1']) else c for c in df_s1.columns]
df_s1.columns = [
    re.sub(r'score 1\.(\d+)', r'score \1',
           re.sub(r'score 1$', 'score', c)
    )
    for c in df_s1.columns
]

df_s2 = df_learn[identifiers + score2_cols].copy()
df_s2['Session_order'] = 2
# df_s2.columns = [c.replace('2', '').strip() if any(x in c for x in ['2.', 'score 2']) else c for c in df_s2.columns]
df_s2.columns = [
    re.sub(r'score 2\.(\d+)', r'score \1',
           re.sub(r'score 2$', 'score', c)
    )
    for c in df_s2.columns
]

# 合并成一个 Long Format 的 Score 表
df_score_long = pd.concat([df_s1, df_s2], axis=0)

# --- 5. Final Merge: 把 Score 贴进每一行录制数据 ---
df_final = pd.merge(df_valid_records, df_score_long, on=identifiers + ['Session_order'], how='inner')

# --- 具体的详细统计 ---

# 1) 最终成功匹配的文件数
matched_files_count = df_final['File_name'].nunique()

# 2) 成功匹配的 4 维唯一标识符数量 (Participant + Condition + Story + Recording_date)
unique_full_identifiers = df_final.groupby(identifiers).ngroups

# 3) 成功匹配的 3 维唯一标识符数量 (Participant + Condition + Story)
unique_exp_units_3d = df_final.groupby(['Participant', 'Condition', 'Story']).ngroups

# 4) 唯一的参与者数量
unique_participants = df_final['Participant'].nunique()


# --- 打印详细报告 ---
print("-" * 50)
print(f"【1. 原始数据统计】")
print(f"目录下一共有录制文件 (Parquet): {total_files_at_start} 个")
print(f"这些合法组(每一组应有2个file）对应的文件总数: {total_valid_files} 个")

print(f"\n【2. 最终匹配统计】")
print(f"最终成功匹配 Score 并保留的文件数: {matched_files_count} 个")
# 既然日期不再是标识符，这两个统计现在在数值上是一样的，保留一个最准确的描述即可
print(f"成功匹配的唯一实验单元 (Participant + Condition + Story): {unique_exp_units_3d}")
print(f"成功匹配的唯一参与者数量 (Participant): {unique_participants}")

df_final.to_parquet(OUTPUTS_DIR + '/gaze_learn_processing/'
                'recordings_with_scores.parquet')


# --- 6. Validation ---
print("\n" + "="*20 + " Validation Starts " + "="*20)

# 抽查 1: 检查 Session 1 是否永远早于 Session 2
# time_check = df_final.groupby(['Participant', 'Condition', 'Story', 'Recording_date', 'Session_order'])['Recording timestamp'].min().unstack()
time_check = df_final.groupby(identifiers + ['Session_order'])['Recording timestamp'].min().unstack()
time_errors = time_check[time_check[1] >= time_check[2]]
if len(time_errors) == 0:
    print("✅ 时间顺序验证：通过 (Session 1 均早于 Session 2)")
else:
    print(f"❌ 时间顺序错误：发现 {len(time_errors)} 组异常")

# 抽查 2: 检查文件内部的分数一致性
score_cols = [c for c in df_final.columns if 'score' in c.lower()]
consistency = df_final.groupby('File_name')[score_cols].nunique()
if (consistency > 1).any().any():
    print("❌ 分数一致性错误：某些文件内存在多个不同的分数值")
else:
    print("✅ 分数一致性验证：通过 (每个文件的分数唯一)")

# 抽查 3: 打印一个随机样本肉眼确认
sample_p = df_final['Participant'].unique()[0]
print(f"\n[肉眼抽查样本 - 参与者: {sample_p}]")
test_case = df_final[df_final['Participant'] == sample_p][['Session_order',
                                                           'File_name',
                                                           'Condition',
                                                           'Story',
                                                           'Recording_date']
                                                          + score_cols].drop_duplicates()
test_case.to_csv(OUTPUTS_DIR + '/gaze_learn_processing/'
                 'test_case.csv',index=False)
print('Test case saved at: outputs/gaze_learn_processing/test_case.csv')

