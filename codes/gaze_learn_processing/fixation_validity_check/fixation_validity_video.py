import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
import cv2
import numpy as np
import pandas as pd
from collections import deque
from tqdm import tqdm

# =========================================================
# Paths
# =========================================================

VIDEO_PATH = THESIS_DIR + "/data/Video's Gaze/Kasteel_Complex_GOED.mp4"
CSV_PATH = OUTPUTS_DIR + "/gaze_learn_processing/gaze_cleaned/Masterproef_Logopedie Recording101_cleaned.csv"
OUTPUT_PATH = "../../Recording101_fixation_debug.mp4"

# =========================================================
# Read CSV
# =========================================================

df = pd.read_csv(CSV_PATH)

df = df.sort_values("Recording timestamp").reset_index(drop=True)

timestamps = df["Recording timestamp"].values

gaze_x = df["Gaze point X"].values
gaze_y = df["Gaze point Y"].values

fix_x = df["Fixation point X"].values
fix_y = df["Fixation point Y"].values

event_type = df["Eye movement type"].values
event_index = df["Eye movement type index"].values

# =========================================================
# Video
# =========================================================

cap = cv2.VideoCapture(VIDEO_PATH)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Total frames: {total_frames}")

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

# =========================================================
# Alignment
# =========================================================

video_start_ts = timestamps[0]

frame = 0

current_fix = None
fix_start_ts = None

trail = deque(maxlen=int(fps * 0.5))     # 0.5 second history

# =========================================================
# Main loop
# =========================================================
pbar = tqdm(total=total_frames, desc="Processing video")
while True:

    ok, img = cap.read()

    if not ok:
        break

    current_ts = video_start_ts + frame / fps * 1e6

    idx = np.searchsorted(timestamps, current_ts)

    if idx >= len(df):
        break

    gx = gaze_x[idx]
    gy = gaze_y[idx]

    fx = fix_x[idx]
    fy = fix_y[idx]

    current_type = event_type[idx]
    current_index = event_index[idx]

    is_fixation = current_type == "Fixation"

    # -----------------------------
    # Skip missing gaze
    # -----------------------------

    if not np.isnan(gx) and not np.isnan(gy):

        gx = int(gx)
        gy = int(gy)

        trail.append((gx, gy))

    # -----------------------------
    # Fixation timer
    # -----------------------------

    if is_fixation:

        fixation_id = current_index

        if fixation_id != current_fix:
            current_fix = fixation_id
            fix_start_ts = timestamps[idx]

        duration = (timestamps[idx] - fix_start_ts) / 1e6

    else:

        duration = 0

    # =====================================================
    # Draw gaze trail
    # =====================================================

    for p in trail:

        cv2.circle(
            img,
            p,
            2,
            (180,180,180),
            -1
        )

    # =====================================================
    # Draw fixation center
    # =====================================================

    if not np.isnan(fx):

        fx = int(fx)
        fy = int(fy)

        if is_fixation and not np.isnan(fx):
            cv2.circle(
                img,
                (int(fx), int(fy)),
                18,
                (0, 0, 255),
                2
            )

    # =====================================================
    # Draw current gaze
    # =====================================================

    if not np.isnan(gx):

        cv2.circle(
            img,
            (gx,gy),
            6,
            (255,0,0),
            -1
        )

    # =====================================================
    # Text
    # =====================================================

    cv2.putText(
        img,
        f"Time: {frame/fps:.2f}s",
        (20,35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
    )

    cv2.putText(
        img,
        f"{current_type}: {current_index}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        img,
        f"Current Duration: {duration:.2f}s",
        (20,105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
    )

    # =====================================================
    # Long fixation warning
    # =====================================================

    if duration > 5:

        cv2.putText(
            img,
            "LONG FIXATION",
            (20,145),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,255),
            3
        )

    # =====================================================
    # Legend
    # =====================================================

    cv2.circle(img, (20,height-70), 6, (255,0,0), -1)
    cv2.putText(img, "Current gaze sample", (35,height-64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    cv2.circle(img, (20,height-40), 12, (0,0,255), 2)
    cv2.putText(img, "Fixation center", (40,height-34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    writer.write(img)

    frame += 1
    pbar.update(1)
pbar.close()
cap.release()
writer.release()

print("Finished.")