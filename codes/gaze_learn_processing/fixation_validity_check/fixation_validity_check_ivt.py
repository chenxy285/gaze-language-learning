import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
from pathlib import Path

import pandas as pd
import polars as pl
import pymovements as pm

# =====================================================
# CONFIG
# =====================================================

GAZE_FOLDER = Path(
    OUTPUTS_DIR + "/gaze_learn_processing/gaze_cleaned"
)

OUTPUT_CSV = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/gaze_learn_processing/"
    "tobii_vs_pymovements_comparison.csv"
)

# =====================================================
# SCREEN PARAMETERS
# =====================================================

SCREEN_WIDTH_PX = 1920
SCREEN_HEIGHT_PX = 1080

SCREEN_WIDTH_CM = 53
SCREEN_HEIGHT_CM = 30

VIEWING_DISTANCE_CM = 60

SAMPLING_RATE = 60

# =====================================================
# EXPERIMENT
# =====================================================

experiment = pm.Experiment(
    SCREEN_WIDTH_PX,
    SCREEN_HEIGHT_PX,
    SCREEN_WIDTH_CM,
    SCREEN_HEIGHT_CM,
    VIEWING_DISTANCE_CM,
    "center",
    sampling_rate=SAMPLING_RATE
)

# =====================================================
# RESULTS
# =====================================================

results = []

files = sorted(GAZE_FOLDER.glob("*.parquet"))

print(f"Found {len(files)} files")

for i, f in enumerate(files):

    print()
    print("=" * 60)
    print(i + 1, "/", len(files))
    print(f.name)

    try:

        # =================================================
        # LOAD
        # =================================================

        df = pd.read_parquet(f)

        # =================================================
        # TOBII FIXATIONS
        # =================================================

        tobii_fix = (
            df[df["Eye movement type"] == "Fixation"]
            .groupby("Eye movement type index")
            ["Gaze event duration"]
            .max()
        )

        # skip empty files

        if len(tobii_fix) == 0:
            print("No Tobii fixations")
            continue

        # =================================================
        # BUILD PYMOVEMENTS INPUT
        # =================================================

        samples = pl.DataFrame({
            "time": (
                df["Recording timestamp"]
                - df["Recording timestamp"].iloc[0]
            ) / 1000,   # μs -> ms

            "x": df["Gaze point X"],
            "y": df["Gaze point Y"]
        })

        gaze = pm.Gaze(
            samples=samples,
            experiment=experiment,
            pixel_columns=["x", "y"],
            time_column="time",
            time_unit="ms"
        )

        gaze.pix2deg()

        gaze.pos2vel()

        gaze.detect("ivt")

        events_df = gaze.events.frame

        ivt_fix = (
            events_df
            .filter(pl.col("name") == "fixation")
        )

        durations = ivt_fix["duration"].to_numpy()

        # =================================================
        # SAVE RESULTS
        # =================================================

        row = {
            "file": f.stem,

            # Tobii
            "tobii_n_fix": len(tobii_fix),
            "tobii_mean_ms": tobii_fix.mean(),
            "tobii_median_ms": tobii_fix.median(),
            "tobii_max_ms": tobii_fix.max(),

            # IVT
            "ivt_n_fix": len(durations),
            "ivt_mean_ms": durations.mean(),
            "ivt_median_ms": pd.Series(durations).median(),
            "ivt_max_ms": durations.max(),

            # relative differences
            "n_fix_diff_pct":
                (len(durations) - len(tobii_fix))
                / len(tobii_fix) * 100,

            "median_diff_pct":
                (
                    pd.Series(durations).median()
                    - tobii_fix.median()
                )
                / tobii_fix.median() * 100,

            "max_diff_pct":
                (
                    durations.max()
                    - tobii_fix.max()
                )
                / tobii_fix.max() * 100,
        }

        results.append(row)

        print(
            f"Tobii={len(tobii_fix)} | "
            f"IVT={len(durations)}"
        )

    except Exception as e:

        print("ERROR:", e)

# =====================================================
# EXPORT
# =====================================================

results_df = pd.DataFrame(results)

results_df = results_df.round(2)

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)

print()
print("=" * 60)
print("DONE")
print(results_df)
print()
print("Saved:")
print(OUTPUT_CSV)


# 0930
print("\nTimestamp check:")
dt = df["Recording timestamp"].diff()

print(dt.describe())

print(
    "Estimated sampling rate:",
    1 / (dt.median() / 1_000_000)
)
print(gaze.samples)
print(
    events_df
    .sort("duration", descending=True)
    .head(10)
)