import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pymovements as pm


# =====================================================
# CONFIG
# =====================================================

INPUT_FOLDER = Path(
    OUTPUTS_DIR + "/gaze_learn_processing/gaze_idt_input"
)

OUTPUT_FOLDER = Path(
    OUTPUTS_DIR + "/gaze_learn_processing/gaze_idt"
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

# 6 samples at 60 Hz ≈ 100 ms
IDT_MIN_DURATION_SAMPLES = 6

IDT_SAMPLE_DURATION_MS = (
    1000 / SAMPLING_RATE
)

# Dispersion threshold in visual degrees
IDT_DISPERSION_THRESHOLD = 1.0


# =====================================================
# PYMOVEMENTS EXPERIMENT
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
# IDT DETECTION
# =====================================================

def detect_idt_fixations(df):

    # -------------------------------------------------
    # Build pymovements input
    #
    # Tobii Recording timestamp = microseconds
    # Convert to milliseconds
    # -------------------------------------------------

    samples = pl.DataFrame({

        "time": (
            (
                df["Recording timestamp"]
                - df["Recording timestamp"].iloc[0]
            ) / 1000
        ),

        "x": df["Gaze point X"].to_numpy(),

        "y": df["Gaze point Y"].to_numpy()
    })

    # -------------------------------------------------
    # Create Gaze object
    # -------------------------------------------------

    gaze = pm.Gaze(
        samples=samples,
        experiment=experiment,
        pixel_columns=["x", "y"],
        time_column="time",
        time_unit="ms"
    )

    # -------------------------------------------------
    # Pixel → visual degree
    # -------------------------------------------------

    gaze.pix2deg()

    # -------------------------------------------------
    # IDT
    # -------------------------------------------------

    idt_events = pm.events.detection.idt(
        positions=gaze.samples["position"],
        minimum_duration=IDT_MIN_DURATION_SAMPLES,
        dispersion_threshold=IDT_DISPERSION_THRESHOLD,
        include_nan=False
    )

    idt_fix = (
        idt_events.frame
        .filter(
            pl.col("name") == "fixation"
        )
    )

    return idt_fix


# =====================================================
# CONVERT IDT EVENTS TO TOBII-COMPATIBLE DATA
# =====================================================

def convert_idt_to_dataframe(
    df,
    idt_fix
):

    results = []

    # -------------------------------------------------
    # Each IDT event is one fixation
    # -------------------------------------------------

    for fixation_id, row in enumerate(
        idt_fix.iter_rows(named=True),
        start=1
    ):

        onset = int(row["onset"])
        duration_samples = int(
            row["duration"]
        )

        # ---------------------------------------------
        # IMPORTANT:
        #
        # IDT duration is number of samples because
        # timesteps=None.
        #
        # Therefore use:
        #
        # onset : onset + duration
        # ---------------------------------------------

        offset = onset + duration_samples

        fixation_samples = df.iloc[
            onset:offset
        ].copy()

        if fixation_samples.empty:
            continue

        # ---------------------------------------------
        # Fixation duration
        # ---------------------------------------------

        duration_ms = (
            duration_samples
            * IDT_SAMPLE_DURATION_MS
        )

        # ---------------------------------------------
        # Fixation centroid
        # ---------------------------------------------

        fix_x = fixation_samples[
            "Gaze point X"
        ].mean()

        fix_y = fixation_samples[
            "Gaze point Y"
        ].mean()

        # ---------------------------------------------
        # First timestamp of fixation
        # ---------------------------------------------

        fixation_timestamp = (
            fixation_samples[
                "Recording timestamp"
            ].iloc[0]
        )

        # ---------------------------------------------
        # Copy every original gaze sample
        # belonging to this fixation
        #
        # This makes the IDT dataframe compatible
        # with the existing feature extraction code.
        # ---------------------------------------------

        for sample_idx in fixation_samples.index:

            sample = fixation_samples.loc[
                sample_idx
            ].copy()

            # -----------------------------------------
            # Replace Tobii event information
            # -----------------------------------------

            sample[
                "Eye movement type"
            ] = "Fixation"

            sample[
                "Eye movement type index"
            ] = fixation_id

            sample[
                "Gaze event duration"
            ] = duration_ms

            sample[
                "Fixation point X"
            ] = fix_x

            sample[
                "Fixation point Y"
            ] = fix_y

            # Keep fixation timestamp as first sample
            # timestamp is still the original sample
            # timestamp in the Gaze data.

            results.append(
                sample
            )

    if not results:
        return pd.DataFrame()

    df_idt = pd.DataFrame(
        results
    ).reset_index(drop=True)

    return df_idt


# =====================================================
# PROCESS ONE FILE
# =====================================================

def process_file(f):

    print(
        f"\nProcessing: {f.name}"
    )

    df = pd.read_parquet(f)

    # Make sure samples are sorted
    df = (
        df.sort_values(
            "Recording timestamp"
        )
        .reset_index(drop=True)
    )

    # -------------------------------------------------
    # Run IDT
    # -------------------------------------------------

    idt_fix = detect_idt_fixations(
        df
    )

    print(
        f"IDT fixations detected: "
        f"{len(idt_fix)}"
    )

    if len(idt_fix) == 0:

        print(
            "No IDT fixations."
        )

        return pd.DataFrame()

    # -------------------------------------------------
    # Convert to compatible dataframe
    # -------------------------------------------------

    df_idt = convert_idt_to_dataframe(
        df,
        idt_fix
    )

    print(
        f"IDT fixation samples: "
        f"{len(df_idt)}"
    )

    return df_idt


# =====================================================
# MAIN
# =====================================================

def main():

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(
        INPUT_FOLDER.glob(
            "*.parquet"
        )
    )

    print(
        f"Found {len(files)} IDT input files."
    )

    for i, f in enumerate(files):

        print()
        print("=" * 70)
        print(
            f"{i + 1}/{len(files)}"
        )

        try:

            df_idt = process_file(
                f
            )

            if df_idt.empty:
                continue

            # Remove "_idt_input" suffix
            stem = f.stem.replace(
                "_idt_input",
                ""
            )

            output_path = (
                OUTPUT_FOLDER /
                f"{stem}_idt.parquet"
            )

            df_idt.to_parquet(
                output_path,
                index=False
            )

            print(
                f"Saved: {output_path}"
            )

        except Exception as e:

            print(
                f"ERROR: {e}"
            )

    print()
    print("=" * 70)
    print("IDT fixation extraction DONE")


if __name__ == "__main__":
    main()