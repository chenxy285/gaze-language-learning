import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# 1. Load raw Tobii data
# ============================================================

FILE = THESIS_DIR + "/data/Raw data final - gaze/Data export - Masterproef_Logopedie/Masterproef_Logopedie Recording101.xlsx"

df = pd.read_excel(FILE)

# ------------------------------------------------------------
# Keep eye-tracker samples only
# ------------------------------------------------------------

start = df.loc[
    df["Event"] == "VideoStimulusStart",
    "Recording timestamp"
].iloc[0]

end = df.loc[
    df["Event"] == "VideoStimulusEnd",
    "Recording timestamp"
].iloc[0]

df = df[
    (df["Recording timestamp"] >= start) &
    (df["Recording timestamp"] <= end)
].copy()

df = df[df["Sensor"] == "Eye Tracker"].copy()

# ------------------------------------------------------------
# Restrict to video period
# ------------------------------------------------------------



# ============================================================
# 2. Prepare gaze coordinates
# ============================================================

df["x"] = pd.to_numeric(df["Gaze point X"], errors="coerce")
df["y"] = pd.to_numeric(df["Gaze point Y"], errors="coerce")

df["time"] = df["Recording timestamp"] - start

# ============================================================
# 3. Calculate gaze velocity in pixels / second
# ============================================================

dx = df["x"].diff()
dy = df["y"].diff()
dt = df["time"].diff() / 1000000.0   # ms -> seconds

velocity = np.sqrt(dx**2 + dy**2) / dt

# Remove invalid values
velocity[
    (~np.isfinite(velocity)) |
    (dt <= 0)
] = np.nan

df["velocity"] = velocity

# ============================================================
# 4. Plot velocity: full view
# ============================================================

fig, ax = plt.subplots(figsize=(16, 6))

ax.plot(
    df["time"] / 1000000,
    df["velocity"],
    linewidth=0.7,
    label="Gaze velocity"
)

# ============================================================
# 5. Highlight Tobii fixation periods
# ============================================================

fix = df["Eye movement type"].eq("Fixation")

# Find continuous fixation blocks
fix_change = fix.ne(fix.shift()).cumsum()

for _, block in df[fix].groupby(fix_change):

    start_time = block["time"].iloc[0] / 1000000
    end_time = block["time"].iloc[-1] / 1000000

    ax.axvspan(
        start_time,
        end_time,
        alpha=0.25
    )

# ============================================================
# 6. Formatting
# ============================================================

ax.set_xlabel("Time (s)")
ax.set_ylabel("Gaze velocity (pixels/s)")

ax.set_title(
    "Gaze velocity and Tobii-detected fixations"
)

ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()


# ============================================================
# 7. Zoom-in plots every x seconds
# ============================================================

ZOOM_WINDOW = 10  # seconds

time_sec = df["time"] / 1000000

total_duration = time_sec.max()

# Generate windows:
# 0–50, 50–100, 100–150, ...
window_starts = np.arange(
    0,
    total_duration,
    ZOOM_WINDOW
)

for window_start in window_starts:

    window_end = min(
        window_start + ZOOM_WINDOW,
        total_duration
    )

    # ----------------------------------------
    # Select data in this time window
    # ----------------------------------------

    mask = (
        (time_sec >= window_start) &
        (time_sec <= window_end)
    )

    df_zoom = df[mask].copy()

    if len(df_zoom) == 0:
        continue

    # ----------------------------------------
    # Plot
    # ----------------------------------------

    fig, ax = plt.subplots(
        figsize=(16, 6)
    )

    ax.plot(
        df_zoom["time"] / 1000000,
        df_zoom["velocity"],
        linewidth=0.8,
        label="Gaze velocity"
    )

    # ----------------------------------------
    # Highlight fixation blocks
    # ----------------------------------------

    fix_zoom = (
        df_zoom["Eye movement type"]
        .eq("Fixation")
    )

    fix_change_zoom = (
        fix_zoom
        .ne(fix_zoom.shift())
        .cumsum()
    )

    for _, block in df_zoom[fix_zoom].groupby(
        fix_change_zoom
    ):

        fixation_start = (
            block["time"].iloc[0]
            / 1000000
        )

        fixation_end = (
            block["time"].iloc[-1]
            / 1000000
        )

        ax.axvspan(
            fixation_start,
            fixation_end,
            alpha=0.25
        )

    # ----------------------------------------
    # Formatting
    # ----------------------------------------

    ax.set_xlim(
        window_start,
        window_end
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_ylabel(
        "Gaze velocity (pixels/s)"
    )

    ax.set_title(
        f"Gaze velocity and Tobii-detected fixations "
        f"({window_start:.0f}–{window_end:.0f} s)"
    )

    ax.grid(
        alpha=0.2
    )

    plt.tight_layout()

    OUTPUT_FOLDER = (
        THESIS_DIR + "/"
        "thesis_codes/outputs/fixation_validity_check/Recording101_velocity"
    )

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    output_path = os.path.join(
        OUTPUT_FOLDER,
        f"Recording101_{window_start:.0f}-{window_end:.0f}s.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()