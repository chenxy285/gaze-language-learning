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
    "tobii_vs_pymovements_ivt_idt_comparison.csv"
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
# IDT PARAMETERS
# =====================================================

# IDT minimum fixation duration
#
# At 60 Hz:
# 1 sample ≈ 16.67 ms
# 6 samples ≈ 100 ms
#
# IMPORTANT:
# When timesteps=None, pymovements IDT duration
# is expressed in number of samples.
#
IDT_MIN_DURATION_SAMPLES = 6

IDT_SAMPLE_DURATION_MS = 1000 / SAMPLING_RATE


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

print(
    f"IDT minimum duration: "
    f"{IDT_MIN_DURATION_SAMPLES} samples "
    f"≈ {IDT_MIN_DURATION_SAMPLES * IDT_SAMPLE_DURATION_MS:.2f} ms"
)


# =====================================================
# LOOP THROUGH FILES
# =====================================================

for i, f in enumerate(files):

    print()
    print("=" * 70)
    print(f"{i + 1} / {len(files)}")
    print(f.name)

    try:

        # =================================================
        # LOAD DATA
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

        if len(tobii_fix) == 0:
            print("No Tobii fixations")
            continue


        # =================================================
        # BUILD PYMOVEMENTS INPUT
        # =================================================

        samples = pl.DataFrame({

            # Original timestamp:
            # microseconds (μs)
            #
            # Convert to milliseconds (ms)
            #

            "time": (
                df["Recording timestamp"]
                - df["Recording timestamp"].iloc[0]
            ) / 1000,

            "x": df["Gaze point X"],

            "y": df["Gaze point Y"]

        })


        # =================================================
        # CREATE GAZE OBJECT
        # =================================================

        gaze = pm.Gaze(

            samples=samples,

            experiment=experiment,

            pixel_columns=[
                "x",
                "y"
            ],

            time_column="time",

            time_unit="ms"

        )


        # =================================================
        # PIXEL → DEGREE
        # =================================================

        gaze.pix2deg()


        # =================================================
        # IVT
        # =================================================

        gaze.pos2vel()

        gaze.detect("ivt")

        ivt_events = gaze.events.frame

        ivt_fix = (
            ivt_events
            .filter(
                pl.col("name") == "fixation"
            )
        )

        ivt_durations = (
            ivt_fix["duration"]
            .to_numpy()
        )


        # =================================================
        # IDT
        # =================================================
        #
        # IMPORTANT:
        #
        # We do NOT provide timesteps here.
        #
        # Therefore:
        #
        # IDT duration = number of samples
        #
        # minimum_duration=6
        # means minimum 6 samples
        # ≈ 100 ms at 60 Hz.
        #
        # We convert the resulting durations
        # from samples → milliseconds below.
        #

        idt_events = pm.events.detection.idt(

            positions=gaze.samples["position"],

            minimum_duration=IDT_MIN_DURATION_SAMPLES,

            dispersion_threshold=1.0,

            include_nan=False

        )


        idt_fix = (
            idt_events
            .frame
            .filter(
                pl.col("name") == "fixation"
            )
        )


        # Raw IDT duration:
        # number of samples

        idt_durations_samples = (
            idt_fix["duration"]
            .to_numpy()
        )


        # Convert:
        #
        # samples → milliseconds
        #

        idt_durations_ms = (
            idt_durations_samples
            * IDT_SAMPLE_DURATION_MS
        )


        # =================================================
        # CHECK EMPTY RESULTS
        # =================================================

        if len(ivt_durations) == 0:
            print("No IVT fixations")
            continue

        if len(idt_durations_ms) == 0:
            print("No IDT fixations")
            continue


        # =================================================
        # STATISTICS
        # =================================================

        tobii_median = tobii_fix.median()
        ivt_median = pd.Series(ivt_durations).median()
        idt_median = pd.Series(idt_durations_ms).median()


        # =================================================
        # SAVE RESULTS
        # =================================================

        row = {

            "file": f.stem,


            # ---------------------------------------------
            # TOBII
            # ---------------------------------------------

            "tobii_n_fix":
                len(tobii_fix),

            "tobii_mean_ms":
                tobii_fix.mean(),

            "tobii_median_ms":
                tobii_median,

            "tobii_max_ms":
                tobii_fix.max(),


            # ---------------------------------------------
            # IVT
            # ---------------------------------------------

            "ivt_n_fix":
                len(ivt_durations),

            "ivt_mean_ms":
                ivt_durations.mean(),

            "ivt_median_ms":
                ivt_median,

            "ivt_max_ms":
                ivt_durations.max(),


            # ---------------------------------------------
            # IDT
            # ---------------------------------------------

            "idt_n_fix":
                len(idt_durations_ms),

            "idt_mean_ms":
                idt_durations_ms.mean(),

            "idt_median_ms":
                idt_median,

            "idt_max_ms":
                idt_durations_ms.max(),


            # ---------------------------------------------
            # IVT vs TOBII
            # ---------------------------------------------

            "ivt_n_fix_diff_pct":
                (
                    len(ivt_durations)
                    - len(tobii_fix)
                )
                / len(tobii_fix)
                * 100,

            "ivt_median_diff_pct":
                (
                    ivt_median
                    - tobii_median
                )
                / tobii_median
                * 100,

            "ivt_max_diff_pct":
                (
                    ivt_durations.max()
                    - tobii_fix.max()
                )
                / tobii_fix.max()
                * 100,


            # ---------------------------------------------
            # IDT vs TOBII
            # ---------------------------------------------

            "idt_n_fix_diff_pct":
                (
                    len(idt_durations_ms)
                    - len(tobii_fix)
                )
                / len(tobii_fix)
                * 100,

            "idt_median_diff_pct":
                (
                    idt_median
                    - tobii_median
                )
                / tobii_median
                * 100,

            "idt_max_diff_pct":
                (
                    idt_durations_ms.max()
                    - tobii_fix.max()
                )
                / tobii_fix.max()
                * 100,
        }


        results.append(row)


        # =================================================
        # PRINT SUMMARY
        # =================================================

        print(
            f"Tobii={len(tobii_fix)} | "
            f"IVT={len(ivt_durations)} | "
            f"IDT={len(idt_durations_ms)}"
        )


        print(
            f"Median duration: "
            f"Tobii={tobii_median:.1f} ms | "
            f"IVT={ivt_median:.1f} ms | "
            f"IDT={idt_median:.1f} ms"
        )


        print(
            f"Max duration: "
            f"Tobii={tobii_fix.max():.1f} ms | "
            f"IVT={ivt_durations.max():.1f} ms | "
            f"IDT={idt_durations_ms.max():.1f} ms"
        )


        # =================================================
        # OPTIONAL DEBUG FOR THIS FILE
        # =================================================

        print(
            f"IDT raw duration range: "
            f"{idt_durations_samples.min()}–"
            f"{idt_durations_samples.max()} samples"
        )

        print(
            f"IDT converted duration range: "
            f"{idt_durations_ms.min():.1f}–"
            f"{idt_durations_ms.max():.1f} ms"
        )


    except Exception as e:

        print("ERROR:", e)


# =====================================================
# EXPORT RESULTS
# =====================================================

results_df = pd.DataFrame(results)

results_df = results_df.round(2)

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# =====================================================
# FINAL OUTPUT
# =====================================================

print()
print("=" * 70)
print("DONE")

print()
print(results_df)

print()
print("Saved:")
print(OUTPUT_CSV)


# =====================================================
# DEBUG LAST PROCESSED FILE
# =====================================================

if len(results) > 0:

    print()
    print("=" * 70)
    print("IDT DEBUG INFORMATION — LAST PROCESSED FILE")


    # -------------------------------------------------
    # RAW IDT EVENTS
    # -------------------------------------------------

    print("\nIDT raw events:")

    print(
        idt_events.frame
    )


    # -------------------------------------------------
    # LONGEST IDT FIXATIONS
    # -------------------------------------------------

    print("\nIDT duration raw (samples):")

    print(
        idt_events.frame
        .filter(
            pl.col("name") == "fixation"
        )
        .select([
            "onset",
            "offset",
            "duration"
        ])
        .sort(
            "duration",
            descending=True
        )
        .head(20)
    )


    # -------------------------------------------------
    # IDT DURATION STATISTICS
    # -------------------------------------------------

    print("\nIDT duration statistics (samples):")

    print(
        pd.Series(
            idt_durations_samples
        ).describe()
    )


    print("\nIDT duration statistics (ms):")

    print(
        pd.Series(
            idt_durations_ms
        ).describe()
    )


    # -------------------------------------------------
    # SMALL IDT DURATIONS
    # -------------------------------------------------

    print("\nIDT duration unique small values (samples):")

    print(
        sorted(
            idt_events.frame
            .filter(
                pl.col("name") == "fixation"
            )["duration"]
            .unique()
            .to_list()
        )[:30]
    )


    # -------------------------------------------------
    # MINIMUM DURATION CHECK
    # -------------------------------------------------

    print()

    print(
        "IDT minimum duration setting:"
    )

    print(
        f"{IDT_MIN_DURATION_SAMPLES} samples "
        f"≈ "
        f"{IDT_MIN_DURATION_SAMPLES * IDT_SAMPLE_DURATION_MS:.2f} ms"
    )


    # -------------------------------------------------
    # SAMPLING INTERVAL
    # -------------------------------------------------

    print("\nSampling interval (μs):")

    print(
        df["Recording timestamp"]
        .diff()
        .describe()
    )


    # -------------------------------------------------
    # TIMESTAMP GAP CHECK
    # -------------------------------------------------

    timestamp_diff_ms = (
        df["Recording timestamp"]
        .diff()
        / 1000
    )

    print("\nSampling interval (ms):")

    print(
        timestamp_diff_ms.describe()
    )


    print("\nLargest timestamp gaps (ms):")

    print(
        timestamp_diff_ms
        .sort_values(
            ascending=False
        )
        .head(10)
    )


    # -------------------------------------------------
    # LONGEST IDT FIXATION
    # -------------------------------------------------

    first_fix = (
        idt_events.frame
        .filter(
            pl.col("name") == "fixation"
        )
        .sort(
            "duration",
            descending=True
        )
        .head(1)
    )

    print("\nLongest IDT fixation:")

    print(
        first_fix
    )