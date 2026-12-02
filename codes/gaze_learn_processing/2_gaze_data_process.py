import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
from pathlib import Path
import pandas as pd
import numpy as np

#  This file is to conduct data clearning for all recording files. Features extraction is removed here, but will be
#  conducted after matching recording data and learning data.

def data_clean(df):

    len_before = len(df)

    # only keep data rows in between video start and end
    start = df.loc[df["Event"] == "VideoStimulusStart", "Recording timestamp"].iloc[0]
    end = df.loc[df["Event"] == "VideoStimulusEnd", "Recording timestamp"].iloc[0]

    df_video = df[(df["Recording timestamp"] >= start) & (df["Recording timestamp"] <= end)]

    # keep start and end timestamp in columns
    df_video['Video_Start_TS'] = start
    df_video['Video_End_TS'] = end

    # remove invalid rows
    df_valid = df_video.query("`Validity right` == 'Valid' or `Validity left` == 'Valid'")

    # only keep rows of fixation and saccade (eye movement type)
    df_clean = df_valid.query("`Eye movement type` == 'Fixation' or `Eye movement type` == 'Saccade'")

    # only keep fixation > 100ms


    len_after = len(df_clean)
    print(f'Removed {len_before - len_after} ({((len_before - len_after) / len_before) * 100}%) records.')

    # story-conditie name alignment
    mapping = {
        'Timeline1': 'Kasteel_simpel',
        'Timeline6': 'Stad_complex'
    }
    old_values = list(mapping.keys())
    if 'Timeline name' in df_clean.columns:
        has_targets = df_clean['Timeline name'].isin(old_values).any()
        if has_targets:
            df_clean['Timeline name'] = df_clean['Timeline name'].replace(mapping)
            print('Updated Timeline1 or Timeline6')

    # convert to datetime type
    df_clean['Recording date'] = pd.to_datetime(df_clean['Recording date']).dt.strftime('%Y-%m-%d')


    return df_clean


# def features_extract(df, f):
#
#     # only use fixation > 100ms
#     fixations = df[(df["Eye movement type"] == "Fixation") & (df["Gaze event duration"] >= 100)]
#
#     # number of fixations
#     # fixations = df[df["Eye movement type"] == "Fixation"]
#     num_fix = fixations['Eye movement type index'].nunique()
#
#     # fixation durations
#     fix_durations = fixations.groupby("Eye movement type index")["Gaze event duration"].first()
#
#     # 如果该文件没有任何 >100ms 的注视，为了防止报错，可以加个判断
#     if fix_durations.empty:
#         return {"filename": f.stem, "num_fix": 0, "mean_fix_dur": np.nan, "mean_sac_amp": np.nan}  # 简化的空值处理
#
#     mean_fix_dur = fix_durations.mean()
#     min_fix_dur = fix_durations.min()
#     max_fix_dur = fix_durations.max()
#     median_fix_dur = fix_durations.median()
#     std_fix_dur = fix_durations.std()
#
#
#     # saccade amplitude
#     fix_points =  fixations.groupby("Eye movement type index")[["Fixation point X", "Fixation point Y",
#                                                                      "Recording timestamp"]].first()
#     fix_points = fix_points.sort_values("Recording timestamp", ascending=True)
#     dx = fix_points["Fixation point X"].diff()
#     dy = fix_points["Fixation point Y"].diff()
#     saccades = np.sqrt(dx ** 2 + dy ** 2).dropna()
#     mean_sac_amp = saccades.mean()
#     min_sac_amp = saccades.min()
#     max_sac_amp = saccades.max()
#     median_sac_amp = saccades.median()
#     std_sac_amp = saccades.std()
#
#
#     return {
#         "filename": f.stem,
#         "num_fix": num_fix,
#         "mean_fix_dur": mean_fix_dur,
#         "min_fix_dur": min_fix_dur,
#         "max_fix_dur": max_fix_dur,
#         "median_fix_dur": median_fix_dur,
#         "std_fix_dur": std_fix_dur,
#         "mean_sac_amp": mean_sac_amp,
#         "min_sac_amp": min_sac_amp,
#         "max_sac_amp": max_sac_amp,
#         "median_sac_amp": median_sac_amp,
#         "std_sac_amp": std_sac_amp
#     }


def main():

    # data input
    gaze_data_folder = Path(
        THESIS_DIR + '/data/Raw data final - gaze/Data export - Masterproef_Logopedie')
    gaze_files = sorted(gaze_data_folder.rglob("*.parquet"))

    results = []
    for n, f in enumerate(gaze_files):
        print(n)

        # read data
        df_gaze = pd.read_parquet(f)

        # data cleaning
        df_cleaned = data_clean(df_gaze)
        df_cleaned.to_parquet(OUTPUTS_DIR + f'/gaze_learn_processing/'
                              f'gaze_cleaned/{f.stem}_cleaned.parquet')




if __name__ == '__main__':
    main()
