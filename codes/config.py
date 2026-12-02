"""Central path configuration for the thesis code.

All scripts import their base paths from here instead of hardcoding
absolute paths, so the project still runs after being moved or cloned.

Expected folder layout (THESIS_DIR is the parent of this repository):

    thesis/                      <- THESIS_DIR
    ├── data/                    <- raw gaze exports, learning_data.xlsx, videos (not in git)
    ├── sapiens/                 <- Sapiens pose-estimation inputs/outputs (not in git)
    └── thesis_codes/            <- PROJECT_ROOT (this repository)
        ├── codes/               <- this file lives here
        └── outputs/             <- OUTPUTS_DIR, generated results (not in git)

To use a different location for the data, set the THESIS_DIR environment
variable, e.g.  export THESIS_DIR=/path/to/thesis
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Kept as str so existing string concatenation and os.path.join calls work unchanged.
THESIS_DIR = os.environ.get("THESIS_DIR", str(PROJECT_ROOT.parent))
OUTPUTS_DIR = str(PROJECT_ROOT / "outputs")
