import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
import pandas as pd
import glob
import os
import re


# =====================================================
# 1. IMPORT LEARNING DATA
# =====================================================

df_learn = pd.read_excel(
    THESIS_DIR + "/"
    "data/learning_data.xlsx",
    sheet_name="Combined Eyetracking"
)


df_learn.rename(
    columns={
        "Datum": "Recording_date",
        "Verhaal": "Story",
        "Conditie": "Condition",
        "Geboortedatum": "Date_of_birth",
        "Participant ": "Participant"
    },
    inplace=True
)


# =====================================================
# 2. CLEAN LEARNING DATA
# =====================================================

for col in [
    "Participant",
    "Story",
    "Condition"
]:

    df_learn[col] = (
        df_learn[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )


df_learn["Recording_date"] = (
    pd.to_datetime(
        df_learn["Recording_date"]
    ).dt.normalize()
)


# =====================================================
# 3. SCORE COLUMNS
# =====================================================

score1_cols = [
    c for c in df_learn.columns
    if "1." in c
    and "verbale" in c.lower()
]

score2_cols = [
    c for c in df_learn.columns
    if "2." in c
    and "verbale" in c.lower()
]


score1_cols += [
    c for c in df_learn.columns
    if "total" in c.lower()
    and "1" in c
]

score2_cols += [
    c for c in df_learn.columns
    if "total" in c.lower()
    and "2" in c
]


identifiers = [
    "Participant",
    "Condition",
    "Story"
]


# =====================================================
# 4. LOAD IDT FIXATION FILES
# =====================================================

record_folder = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/gaze_learn_processing/"
    "gaze_idt"
)


all_files = glob.glob(
    os.path.join(
        record_folder,
        "*.parquet"
    )
)


print(
    f"Found {len(all_files)} IDT files."
)


li = []


for filename in all_files:

    df = pd.read_parquet(
        filename
    )

    df["File_name"] = os.path.basename(
        filename
    )

    li.append(df)


if not li:

    raise RuntimeError(
        "No IDT parquet files found."
    )


df_records = pd.concat(
    li,
    axis=0,
    ignore_index=True
)


# =====================================================
# 5. FORMAT RECORD IDENTIFIERS
# =====================================================

df_records[
    ["Story", "Condition"]
] = (
    df_records["Timeline name"]
    .str.split(
        "_",
        expand=True
    )[[0, 1]]
)


pattern = r"(\D*)(\d+)_(.*)"


df_records["Participant"] = (
    df_records["Participant name"]
    .str.replace(
        pattern,
        r"\3\2",
        regex=True
    )
)


df_records.rename(
    columns={
        "Recording date":
        "Recording_date"
    },
    inplace=True
)


for col in [
    "Participant",
    "Story",
    "Condition"
]:

    df_records[col] = (
        df_records[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )


df_records["Recording_date"] = (
    pd.to_datetime(
        df_records["Recording_date"]
    ).dt.normalize()
)


# =====================================================
# 6. DETERMINE SESSION ORDER
# =====================================================

group_counts = (
    df_records
    .groupby(identifiers)["File_name"]
    .transform("nunique")
)


df_valid_records = (
    df_records[
        group_counts == 2
    ]
    .copy()
)


file_times = (
    df_valid_records
    .groupby(
        identifiers + ["File_name"]
    )["Recording timestamp"]
    .min()
    .reset_index()
)


file_times = (
    file_times
    .sort_values(
        identifiers +
        ["Recording timestamp"]
    )
)


file_times["Session_order"] = (
    file_times
    .groupby(identifiers)
    .cumcount() + 1
)


df_valid_records = pd.merge(
    df_valid_records,
    file_times[
        identifiers +
        [
            "File_name",
            "Session_order"
        ]
    ],
    on=identifiers + ["File_name"]
)


# =====================================================
# 7. DISTRIBUTE SCORES
# =====================================================

df_s1 = df_learn[
    identifiers + score1_cols
].copy()

df_s1["Session_order"] = 1


df_s1.columns = [
    re.sub(
        r"score 1\.(\d+)",
        r"score \1",
        re.sub(
            r"score 1$",
            "score",
            c
        )
    )
    for c in df_s1.columns
]


df_s2 = df_learn[
    identifiers + score2_cols
].copy()

df_s2["Session_order"] = 2


df_s2.columns = [
    re.sub(
        r"score 2\.(\d+)",
        r"score \1",
        re.sub(
            r"score 2$",
            "score",
            c
        )
    )
    for c in df_s2.columns
]


df_score_long = pd.concat(
    [
        df_s1,
        df_s2
    ],
    axis=0
)


# =====================================================
# 8. FINAL MERGE
# =====================================================

df_final = pd.merge(
    df_valid_records,
    df_score_long,
    on=identifiers + ["Session_order"],
    how="inner"
)


# =====================================================
# 9. VALIDATION
# =====================================================

matched_files_count = (
    df_final["File_name"]
    .nunique()
)

unique_exp_units = (
    df_final
    .groupby(identifiers)
    .ngroups
)

unique_participants = (
    df_final["Participant"]
    .nunique()
)


print("-" * 60)

print(
    f"IDT matched files: "
    f"{matched_files_count}"
)

print(
    f"Experiment units: "
    f"{unique_exp_units}"
)

print(
    f"Participants: "
    f"{unique_participants}"
)


# -----------------------------------------------------
# Check session order
# -----------------------------------------------------

time_check = (
    df_final
    .groupby(
        identifiers +
        ["Session_order"]
    )["Recording timestamp"]
    .min()
    .unstack()
)


if (
    1 in time_check.columns
    and 2 in time_check.columns
):

    time_errors = (
        time_check[
            time_check[1] >= time_check[2]
        ]
    )

    if len(time_errors) == 0:

        print(
            "✅ Session order validation passed."
        )

    else:

        print(
            f"❌ Session order errors: "
            f"{len(time_errors)}"
        )


# -----------------------------------------------------
# Check score consistency
# -----------------------------------------------------

score_cols = [
    c for c in df_final.columns
    if "score" in c.lower()
]


consistency = (
    df_final
    .groupby("File_name")[score_cols]
    .nunique()
)


if (consistency > 1).any().any():

    print(
        "❌ Score consistency error."
    )

else:

    print(
        "✅ Score consistency passed."
    )


# =====================================================
# 10. SAVE
# =====================================================

output_path = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/gaze_learn_processing/"
    "recordings_with_scores_idt.parquet"
)


df_final.to_parquet(
    output_path,
    index=False
)


print(
    f"\nSaved:\n{output_path}"
)