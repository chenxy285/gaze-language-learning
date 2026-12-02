import pandas as pd
import numpy as np
import os
import glob


# ==========================================
# CORE SETTINGS
# ==========================================

MODALITIES = [
    'feature',
    'haar',
    'ccf'
]

BUFFER_S = 1.0

MEASURE = 'median'


print("\n===================================")
print("Selected modalities:", MODALITIES)
print("Buffer:", BUFFER_S)
print("Measure:", MEASURE)
print("===================================\n")


# ==========================================
# OUTPUT FOLDER
# ==========================================

BASE_OUT_DIR = (
    "/Users/chenxinyu/Documents/Leuven/MAI/thesis/"
    "thesis_codes/outputs/model/"
    "data_prep_idt"
)

modality_tag = "_".join(sorted(MODALITIES))

OUT_DIR = os.path.join(
    BASE_OUT_DIR,
    modality_tag
)


# ==========================================
# PATHS
# ==========================================

PATH_HAAR_STAT = (
    "/Users/chenxinyu/Documents/Leuven/MAI/thesis/"
    "thesis_codes/outputs/AOI_analysis/"
    "haar_statistical_report_idt.csv"
)

PATH_GAZE_STAT = (
    "/Users/chenxinyu/Documents/Leuven/MAI/thesis/"
    "thesis_codes/outputs/data_analysis/"
    "features_statistical_report_idt.csv"
)

PATH_CCF_STAT = (
    "/Users/chenxinyu/Documents/Leuven/MAI/thesis/"
    "thesis_codes/outputs/time_series_analysis/"
    "ccf_statistical_report_idt.csv"
)

PATH_HAAR_RAW = (
    f"/Users/chenxinyu/Documents/Leuven/MAI/thesis/"
    f"thesis_codes/outputs/AOI_analysis/"
    f"haar_idt/haar_summary_{BUFFER_S}.csv"
)

PATH_GAZE_RAW = (
    f"/Users/chenxinyu/Documents/Leuven/MAI/thesis/"
    f"thesis_codes/outputs/gaze_learn_processing/features_idt/"
    f"gesture_features_matched_idt_{BUFFER_S}.csv"
)

PATH_CCF_RAW = (
    f"/Users/chenxinyu/Documents/Leuven/MAI/thesis/"
    f"thesis_codes/outputs/time_series_analysis/"
    f"ccf_results_idt/ccf_results_buffer_{BUFFER_S}.csv"
)

DIR_GROUPS = (
    "/Users/chenxinyu/Documents/Leuven/MAI/thesis/"
    "thesis_codes/outputs/data_analysis/"
    "recallability_groups"
)


# ==========================================
# difficulty mapping
# ==========================================
DIFFICULTY_MAP = {
    'easy': ['Naja', 'Bowo', 'Nopo'],
    'medium': ['Jota', 'Viro', 'Wefu'],
    'hard': ['Smusi', 'Klufy', 'Bripa']
}

word_to_diff = {
    word: diff
    for diff, words in DIFFICULTY_MAP.items()
    for word in words
}


# ==========================================
# SIGNIFICANT FEATURE SELECTION
# ==========================================
def get_sig_features(stat_path, buffer_key):

    if not os.path.exists(stat_path):
        return []

    df_stat = pd.read_csv(stat_path)

    sig_feats = df_stat[
        (df_stat['Source_Buffer'].astype(str).str.contains(str(buffer_key))) &
        (df_stat['P_Value'] < 0.05)
    ]['Feature'].unique().tolist()

    return sig_feats


sig_haar_features = []
sig_gaze_features = []
sig_ccf_features = []

if 'haar' in MODALITIES:
    sig_haar_features = get_sig_features(PATH_HAAR_STAT, BUFFER_S)

if 'feature' in MODALITIES:
    sig_gaze_features = get_sig_features(PATH_GAZE_STAT, BUFFER_S)

if 'ccf' in MODALITIES:
    sig_ccf_features = get_sig_features(PATH_CCF_STAT, BUFFER_S)


# if 'ccf' in MODALITIES:
#
#     # CCF features are always retained
#     # because they are theory-driven core synchrony variables
#
#     sig_ccf_features = [
#         'Peak Rho',
#         'Latency (ms)'
#     ]

print("\n=== Significant Features ===")
print("HAAR:", sig_haar_features)
print("GAZE:", sig_gaze_features)
print("CCF:", sig_ccf_features)


# ==========================================
# LABELS
# ==========================================
group_files = glob.glob(
    os.path.join(DIR_GROUPS, f"*{MEASURE}*.csv")
)

all_labels = []

for f in group_files:

    if "total" in f.lower():
        continue

    df_g = pd.read_csv(f)

    diff_tag = next(
        (d for d in ['easy', 'medium', 'hard']
         if d in f.lower()),
        None
    )

    if diff_tag:

        score_col = next(
            (
                c for c in [
                    f'score_{diff_tag}',
                    f'Verbale_score_{diff_tag}'
                ]
                if c in df_g.columns
            ),
            None
        )

        if MEASURE == "median" and score_col:

            df_filtered = df_g[
                df_g[score_col] != df_g['benchmark_value']
            ].copy()

            df_g = df_filtered

            df_g['Target'] = (
                df_g[score_col] > df_g['benchmark_value']
            ).astype(int)

        else:

            df_g['Target'] = df_g[
                'recallability_group'
            ].map({
                'high': 1,
                'low': 0
            })

        df_g['File_base'] = (
            df_g['File_name']
            .str.replace('_cleaned_idt.parquet', '', regex=False)
            .str.strip()
        )

        df_g['Difficulty_Tag'] = diff_tag

        all_labels.append(
            df_g[
                ['File_base', 'Target', 'Difficulty_Tag']
            ]
        )

df_target_merged = (
    pd.concat(all_labels)
    .drop_duplicates()
)


# ==========================================
# FEATURE TABLES
# ==========================================
feature_tables = []


# ==========================================
# HAAR
# ==========================================
if 'haar' in MODALITIES:

    print("\nLoading HAAR...")

    df_haar_raw = pd.read_csv(PATH_HAAR_RAW)

    for col in ['ile_name', 'File_name', 'file_name']:

        if col in df_haar_raw.columns:
            df_haar_raw.rename(
                columns={col: 'file_name'},
                inplace=True
            )
            break

    df_haar_raw['File_base'] = (
        df_haar_raw['file_name']
        .str.replace(r'_idt\.parquet$', '', regex=True)
        .str.strip()
    )

    df_haar_agg = (
        df_haar_raw
        .groupby([
            'File_base',
            'Participant',
            'Story',
            'Condition',
            'Word'
        ])[sig_haar_features]
        .mean()
        .reset_index()
    )

    # 删除 conditional duration features
    drop_features = [
        'Avg_Hand_Fix_Duration',
        'Avg_Head_Fix_Duration'
    ]

    existing_drop = [
        c for c in drop_features
        if c in df_haar_agg.columns
    ]

    df_haar_agg = df_haar_agg.drop(
        columns=existing_drop
    )

    feature_tables.append(df_haar_agg)


# ==========================================
# GAZE FEATURES
# ==========================================
if 'feature' in MODALITIES:

    print("\nLoading GAZE features...")

    df_gaze_raw = pd.read_csv(PATH_GAZE_RAW)

    for col in ['ile_name', 'File_name', 'file_name']:

        if col in df_gaze_raw.columns:
            df_gaze_raw.rename(
                columns={col: 'file_name'},
                inplace=True
            )
            break

    df_gaze_raw['File_base'] = (
        df_gaze_raw['file_name']
        .str.replace(r'_idt\.parquet$', '', regex=True)
        .str.strip()
    )

    gaze_keep_cols = [
        'File_base',
        'Word'
    ] + sig_gaze_features

    if 'Session_order' in df_gaze_raw.columns:
        gaze_keep_cols.append('Session_order')

    df_gaze_sub = (
        df_gaze_raw[gaze_keep_cols]
        .drop_duplicates(
            subset=['File_base', 'Word']
        )
    )

    feature_tables.append(df_gaze_sub)


# ==========================================
# CCF
# ==========================================
if 'ccf' in MODALITIES:

    print("\nLoading CCF features...")

    df_ccf_raw = pd.read_csv(PATH_CCF_RAW)

    for col in ['ile_name', 'File_name', 'file_name']:

        if col in df_ccf_raw.columns:
            df_ccf_raw.rename(
                columns={col: 'file_name'},
                inplace=True
            )
            break

    df_ccf_raw['File_base'] = (
        df_ccf_raw['file_name']
        .str.replace(r'_idt\.parquet$', '', regex=True)
        .str.strip()
    )

    # synchrony existence feature
    if 'Peak Rho' in df_ccf_raw.columns:

        df_ccf_raw['Has_Synchrony'] = (
            df_ccf_raw['Peak Rho'] > 0
        ).astype(int)

        if 'Has_Synchrony' not in sig_ccf_features:
            sig_ccf_features.append('Has_Synchrony')

    # aggregate occurrence -> participant×word
    df_ccf_agg = (
        df_ccf_raw
        .groupby([
            'File_base',
            'Word'
        ])[sig_ccf_features]
        .mean()
        .reset_index()
    )

    # latency special handling
    latency_cols = [
        c for c in df_ccf_agg.columns
        if 'Latency' in c
    ]

    for col in latency_cols:
        df_ccf_agg[col] = (
            df_ccf_agg[col]
            .fillna(9999)
        )

    feature_tables.append(df_ccf_agg)


# ==========================================
# MERGE FEATURE TABLES
# ==========================================
print("\nMerging feature tables...")

# print("\n=== FEATURE TABLE SIZES ===")
#
# for i, df in enumerate(feature_tables):
#     print(f"\nTable {i}:")
#     print("Rows:", len(df))
#     print("Columns:", df.columns.tolist())
#
#     if 'File_base' in df.columns:
#         print("File_base:", df['File_base'].nunique())
#
#     if 'Word' in df.columns:
#         print("Word:", df['Word'].unique())
#
#     print(df[['File_base', 'Word']].head())
#
#
# # ============================================================
# # MERGE DIAGNOSTIC
# # ============================================================
#
# df_features_combined = feature_tables[0].copy()
#
# print("\n=== START MERGING ===")
# print("Initial table rows:", len(df_features_combined))
#
# for i, next_df in enumerate(feature_tables[1:], start=1):
#
#     merge_keys = list(
#         set(df_features_combined.columns) &
#         set(next_df.columns)
#     )
#
#     merge_keys = [
#         c for c in merge_keys
#         if c in ['File_base', 'Word', 'Participant', 'Story', 'Condition']
#     ]
#
#     print(f"\n--- Merge with Table {i} ---")
#     print("Merge keys:", merge_keys)
#
#     print("Before:", len(df_features_combined))
#     print("Next table:", len(next_df))
#
#     # 看 key 是否真的有交集
#     left_keys = df_features_combined[merge_keys].drop_duplicates()
#     right_keys = next_df[merge_keys].drop_duplicates()
#
#     matched_keys = pd.merge(
#         left_keys,
#         right_keys,
#         on=merge_keys,
#         how='inner'
#     )
#
#     print("Unique left keys:", len(left_keys))
#     print("Unique right keys:", len(right_keys))
#     print("Matched keys:", len(matched_keys))
#
#     df_features_combined = pd.merge(
#         df_features_combined,
#         next_df,
#         on=merge_keys,
#         how='inner'
#     )
#
#     print("After:", len(df_features_combined))
#
#
# print("\n=== AFTER FEATURE MERGE ===")
# print("Rows:", len(df_features_combined))
#
# if len(df_features_combined) > 0:
#     print(df_features_combined[
#         ['File_base', 'Word']
#     ].head())
#
#
# # ============================================================
# # DIFFICULTY
# # ============================================================
#
# df_features_combined['Difficulty_Tag'] = (
#     df_features_combined['Word'].map(word_to_diff)
# )
#
# print("\n=== DIFFICULTY CHECK ===")
# print(df_features_combined['Difficulty_Tag'].value_counts(dropna=False))
#
#
# # ============================================================
# # LABEL MERGE DIAGNOSTIC
# # ============================================================
#
# print("\n=== LABEL TABLE ===")
# print("Label rows:", len(df_target_merged))
# print(
#     "Label unique File_base:",
#     df_target_merged['File_base'].nunique()
# )
# print(
#     "Label Difficulty:",
#     df_target_merged['Difficulty_Tag'].unique()
# )
#
# print("\nExample feature keys:")
# print(
#     df_features_combined[
#         ['File_base', 'Difficulty_Tag']
#     ].drop_duplicates().head(20)
# )
#
# print("\nExample label keys:")
# print(
#     df_target_merged[
#         ['File_base', 'Difficulty_Tag']
#     ].drop_duplicates().head(20)
# )
#
#
# # Check exact key intersection
# feature_keys = df_features_combined[
#     ['File_base', 'Difficulty_Tag']
# ].drop_duplicates()
#
# label_keys = df_target_merged[
#     ['File_base', 'Difficulty_Tag']
# ].drop_duplicates()
#
# matched_label_keys = pd.merge(
#     feature_keys,
#     label_keys,
#     on=['File_base', 'Difficulty_Tag'],
#     how='inner'
# )
#
# print("\n=== LABEL KEY MATCH ===")
# print("Feature keys:", len(feature_keys))
# print("Label keys:", len(label_keys))
# print("Matched keys:", len(matched_label_keys))
#
#
# # FINAL MERGE
# master_df = pd.merge(
#     df_features_combined,
#     df_target_merged,
#     on=['File_base', 'Difficulty_Tag'],
#     how='inner'
# )
#
# print("\n=== FINAL MERGE ===")
# print("Rows:", len(master_df))
df_features_combined = feature_tables[0]

for next_df in feature_tables[1:]:

    merge_keys = list(
        set(df_features_combined.columns)
        & set(next_df.columns)
    )

    merge_keys = [
        c for c in merge_keys
        if c in [
            'File_base',
            'Word',
            'Participant',
            'Story',
            'Condition'
        ]
    ]

    df_features_combined = pd.merge(
        df_features_combined,
        next_df,
        on=merge_keys,
        how='inner'
    )


# ==========================================
# MERGE LABELS
# ==========================================
df_features_combined['Difficulty_Tag'] = (
    df_features_combined['Word']
    .map(word_to_diff)
)

master_df = pd.merge(
    df_features_combined,
    df_target_merged,
    on=['File_base', 'Difficulty_Tag'],
    how='inner'
)


# ==========================================
# ORDINAL ENCODING
# ==========================================
master_df['Difficulty_Code'] = (
    master_df['Difficulty_Tag']
    .map({
        'easy': 1,
        'medium': 2,
        'hard': 3
    })
)

if 'Session_order' in master_df.columns:

    master_df['Session_order'] = pd.to_numeric(
        master_df['Session_order'],
        errors='coerce'
    )


# ==========================================
# ONE-HOT ENCODING
# ==========================================
categorical_cols = []

if 'Story' in master_df.columns:
    categorical_cols.append('Story')

if 'Condition' in master_df.columns:
    categorical_cols.append('Condition')

if len(categorical_cols) > 0:

    master_df = pd.get_dummies(
        master_df,
        columns=categorical_cols,
        drop_first=False,
        dtype=int
    )


# ==========================================
# NaN AUDIT
# ==========================================
nan_counts = master_df.isna().sum()
nan_counts = nan_counts[nan_counts > 0]

print("\n=== Missing Feature Audit ===")
print(nan_counts.sort_values(ascending=False))


# ==========================================
# DROP NaN
# ==========================================
master_final = master_df.dropna().copy()


# ==========================================
# PURE NUMERIC MODEL TABLE
# ==========================================
string_cols_to_drop = [
    'File_base',
    'Word',
    'Difficulty_Tag',
    'file_name'
]

cols_to_remove = [
    c for c in string_cols_to_drop
    if c in master_final.columns
]

master_modeling = master_final.drop(
    columns=cols_to_remove
)


# ==========================================
# OBJECT AUDIT
# ==========================================
remaining_objects = (
    master_modeling
    .select_dtypes(include=['object', 'str'])
    .columns
)

print("\n=== Modeling Table Audit ===")
print("Rows:", master_modeling.shape[0])
print("Columns:", master_modeling.shape[1])

if len(remaining_objects) > 0:

    print("\n⚠️ Remaining object columns:")
    print(list(remaining_objects))

else:

    print("\n✅ Fully numeric modeling dataset")


# ==========================================
# SAVE
# ==========================================
if not os.path.exists(OUT_DIR):
    os.makedirs(OUT_DIR)

master_final.to_csv(
    os.path.join(
        OUT_DIR,
        f"master_full_info_{BUFFER_S}.csv"
    ),
    index=False
)

master_modeling.to_csv(
    os.path.join(
        OUT_DIR,
        f"master_prediction_data_{BUFFER_S}.csv"
    ),
    index=False
)

print("\n🚀 Saved to:")
print(OUT_DIR)