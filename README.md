# Gaze, gesture and word learning — thesis analysis code

Master's thesis code (KU Leuven, Advanced Master in Artificial Intelligence). Children watched storytelling videos
(`stad`, `kasteel`, `piraat`; `complex` and `simpel` conditions) in which novel
words were introduced together with gestures. This code relates their
eye-tracking behaviour around those gestures to whether they later recalled the
words, through group statistics and predictive models (tree-based ML, LSTM, GRU).

**Thesis:** [AI for Predicting Children's Language Learning](https://repository.teneo.libis.be/delivery/DeliveryManagerServlet?dps_pid=IE98668054)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Folder layout and data

Raw data and generated outputs are **not** in this repository (size, and
participant privacy). The code expects this layout:

```
thesis/                  THESIS_DIR
├── data/                raw gaze exports, learning_data.xlsx, videos
├── sapiens/             Sapiens pose-estimation outputs (AOI bounding boxes)
└── thesis_codes/        this repository
    ├── codes/
    └── outputs/         created by the scripts
```

All paths come from [`codes/config.py`](codes/config.py). If the data lives
elsewhere, set `export THESIS_DIR=/path/to/thesis`.

## Pipeline

Scripts are numbered in run order within each folder; `visual_*.py` scripts
only make figures. Each step reads the previous step's results from `outputs/`.

1. **`gaze_learn_processing/`**: preprocess gaze and link it to learning scores
   - `1`–`3`: convert raw exports to parquet, clean, and check the data
   - `4`: match recordings to learning scores (`learning_data.xlsx`)
   - `5`: extract gaze features, overall and in windows around each gesture
   - `6`: extract fixation locations
   - `fixation_validity_check/`: one-off checks of fixation detection quality
2. **`data_analysis/`**: split trials into high/low recall groups (`1`), collect
   features per group (`2`), and compare groups (`3`: t-tests, Hedges' g, power)
3. **`AOI_analysis/`**: map fixations to hand/head/body/background
   (`1`), compute HAAR attention metrics in gesture windows (`2`), and compare
   recall groups (`3`–`4`)
4. **`time_series_analysis/`**: build gaze sequences (`1`), compute gaze–gesture
   cross-correlation (`2`), and compare recall groups (`3`–`4`)
5. **`model/`**: predict word recall from gaze features
   - `data_prep/1_data_prep.py`: tabular data for tree-based models
   - `data_prep/1c_data_prep_lstm.py`: per-word sequences (3 occurrences) for LSTM/GRU
   - `model_build_tune_best_thres/4_…threshold.py`: Random Forest, XGBoost and
     LightGBM. **Run this first**: it writes the shared participant-level
     train/test split (`outputs/model/participant_split_buf1.0.csv`)
   - `model_build_tune_best_thres/4c_…_LSTM.py`, `4c_…_GRU.py`: sequence models,
     which reuse that split
   - `ablation/5_ablation_ML.py`, `ablation/5b_ablation_DL.py`: remove one
     feature group at a time (basic gaze, HAAR/AOI, CCF synchrony, contextual),
     with hyperparameters fixed to the full-model configuration
6. **`visual_summary.py`**: summary figures

Shared settings: gesture buffer 1.0 s, `random_state=42`, 20 % of participants
held out for testing, 5-fold `StratifiedGroupKFold` grouped by participant.

## `codes/scratch/`

Exploratory scripts, superseded versions and the I-DT fixation variant of the
pipeline. They are not needed to reproduce the thesis results.
