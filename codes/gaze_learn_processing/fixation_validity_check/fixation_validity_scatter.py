import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. Load raw Tobii data
# ============================================================

FILE = THESIS_DIR + "/data/Raw data final - gaze/Data export - Masterproef_Logopedie/Masterproef_Logopedie Recording101.xlsx"

TARGET_FIXATION = 435

df = pd.read_excel(FILE)


# ============================================================
# 2. Keep video period
# ============================================================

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


# ============================================================
# 3. Keep eye-tracker samples
# ============================================================

df = df[
    df["Sensor"] == "Eye Tracker"
].copy()


# ============================================================
# 4. Prepare gaze coordinates
# ============================================================

df["x"] = pd.to_numeric(
    df["Gaze point X"],
    errors="coerce"
)

df["y"] = pd.to_numeric(
    df["Gaze point Y"],
    errors="coerce"
)


# Remove invalid gaze coordinates

df_valid = df[
    df["x"].notna() &
    df["y"].notna()
].copy()


# ============================================================
# 5. Get fixation information
# ============================================================

fix_df = df_valid[
    df_valid["Eye movement type"] == "Fixation"
].copy()


# ============================================================
# 6. Calculate centroid of every fixation
# ============================================================

fixation_centroids = (
    fix_df
    .groupby("Eye movement type index")
    .agg(
        x=("x", "mean"),
        y=("y", "mean"),
        duration=("Gaze event duration", "max")
    )
    .reset_index()
)


# ============================================================
# 7. Target fixation
# ============================================================

target = fixation_centroids[
    fixation_centroids["Eye movement type index"]
    == TARGET_FIXATION
]

if len(target) == 0:
    raise ValueError(
        f"Fixation {TARGET_FIXATION} not found."
    )


target_x = target["x"].iloc[0]
target_y = target["y"].iloc[0]

target_points = fix_df[
    fix_df["Eye movement type index"]
    == TARGET_FIXATION
].copy()


# ============================================================
# 8. Other fixation locations
# ============================================================

other_fixations = fixation_centroids[
    fixation_centroids["Eye movement type index"]
    != TARGET_FIXATION
]


# ============================================================
# 9. Plot
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 7)
)


# ------------------------------------------------------------
# Other fixation locations
# ------------------------------------------------------------

ax.scatter(
    other_fixations["x"],
    other_fixations["y"],
    s=35,
    alpha=0.45,
    label="Other fixation locations"
)


# ------------------------------------------------------------
# Target fixation: all gaze points
# ------------------------------------------------------------

ax.scatter(
    target_points["x"],
    target_points["y"],
    s=12,
    alpha=0.45,
    label=f"Fixation {TARGET_FIXATION} gaze points"
)


# ------------------------------------------------------------
# Target fixation centroid
# ------------------------------------------------------------

ax.scatter(
    target_x,
    target_y,
    s=180,
    marker="X",
    edgecolor="black",
    linewidth=1.2,
    label=f"Fixation {TARGET_FIXATION} centroid"
)


# ============================================================
# 10. Screen boundaries
# ============================================================

ax.set_xlim(
    0,
    1920
)

ax.set_ylim(
    1080,
    0
)


# ============================================================
# 11. Formatting
# ============================================================

ax.set_xlabel(
    "Screen X (pixels)"
)

ax.set_ylabel(
    "Screen Y (pixels)"
)

ax.set_title(
    f"Spatial distribution of Fixation {TARGET_FIXATION}"
)

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.grid(
    alpha=0.2
)

ax.legend()

OUTPUT_FOLDER = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/fixation_validity_check"
)

import os
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_FOLDER,
    f"Recording101_fixation{TARGET_FIXATION}_spatial.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ============================================================
# 12. Plot ONLY target fixation
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 7)
)

# ------------------------------------------------------------
# Fixation 435: all gaze points
# ------------------------------------------------------------

ax.scatter(
    target_points["x"],
    target_points["y"],
    s=15,
    alpha=0.5,
    label=f"Fixation {TARGET_FIXATION} gaze points"
)


# ------------------------------------------------------------
# Fixation 435 centroid
# ------------------------------------------------------------

ax.scatter(
    target_x,
    target_y,
    s=200,
    marker="X",
    edgecolor="black",
    linewidth=1.2,
    label=f"Fixation {TARGET_FIXATION} centroid"
)


# ============================================================
# Zoom into target fixation
# ============================================================

x_min = target_points["x"].min()
x_max = target_points["x"].max()

y_min = target_points["y"].min()
y_max = target_points["y"].max()

x_range = x_max - x_min
y_range = y_max - y_min

# Add 30% padding around the gaze-point range
x_padding = max(x_range * 0.3, 20)
y_padding = max(y_range * 0.3, 20)

ax.set_xlim(
    x_min - x_padding,
    x_max + x_padding
)

ax.set_ylim(
    y_max + y_padding,
    y_min - y_padding
)

# ============================================================
# Formatting
# ============================================================

ax.set_xlabel(
    "Screen X (pixels)"
)

ax.set_ylabel(
    "Screen Y (pixels)"
)

ax.set_title(
    f"Spatial distribution of Fixation {TARGET_FIXATION}"
)

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.grid(
    alpha=0.2
)

ax.legend()


# ============================================================
# Save
# ============================================================

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_FOLDER,
    f"Recording101_fixation{TARGET_FIXATION}_only.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()