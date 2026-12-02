# ============================================================
# model_build_lstm.py
#
# LSTM model for occurrence-level word-learning sequences
#
# Input:
#   master_lstm_full_info_1.0.csv
#
# Sequence:
#   Occurrence 1 -> Occurrence 2 -> Occurrence 3
#
# Final modeling unit:
#   one word sequence = 3 occurrences
#
# Expected:
#   167 complete sequences
#   501 occurrence-level rows
#
# Validation:
#   participant-level train/test split
#   StratifiedGroupKFold CV
#
# ============================================================


import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
import os
import random
import warnings
import seaborn as sns

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold
)

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

import matplotlib.pyplot as plt


warnings.filterwarnings("ignore")


# ============================================================
# CORE SETTINGS
# ============================================================

BUFFER_S = 1.0

RANDOM_STATE = 42

TEST_SIZE = 0.20

N_SPLITS = 5

BATCH_SIZE = 16

EPOCHS = 100

LEARNING_RATE = 0.001


# ============================================================
# OUTPUT
# ============================================================

BASE_OUT_DIR = (
    OUTPUTS_DIR + "/model/results/ccf_feature_haar/dl_full/"
    "model_build_lstm"
)

OUT_DIR = os.path.join(
    BASE_OUT_DIR,
    f"buf{BUFFER_S}_tuning"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


# ============================================================
# INPUT
# ============================================================

PATH_DATA = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/model/"
    "data_prep_lstm/"
    "ccf_feature_haar/"
    f"master_lstm_full_info_{BUFFER_S}.csv"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)


def set_seed(seed=RANDOM_STATE):
    """Reset Python, NumPy and PyTorch RNGs for reproducible model fits."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\n===================================")
print("LSTM MODEL")
print("===================================")

print("Device:", DEVICE)
print("Buffer:", BUFFER_S)
print("Random state:", RANDOM_STATE)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading data...")

df = pd.read_csv(
    PATH_DATA
)

print(
    "Original rows:",
    len(df)
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    'File_base',
    'Word',
    'Participant',
    'Occurrence',
    'Target'
]

missing_required = [
    c for c in required_columns
    if c not in df.columns
]

if missing_required:

    raise ValueError(
        f"Missing required columns: {missing_required}"
    )


# ============================================================
# KEEP ONLY COMPLETE 3-OCCURRENCE SEQUENCES
#
# IMPORTANT:
# dropna() was already performed during data preparation.
# However, incomplete sequences may still remain because
# dropna() removes rows, not entire sequences.
#
# Here we retain only sequences containing:
#   Occurrence 1
#   Occurrence 2
#   Occurrence 3
# ============================================================

print("\n=== Sequence Filtering ===")


sequence_counts = (
    df
    .groupby([
        'File_base',
        'Word'
    ])['Occurrence']
    .nunique()
)


complete_keys = sequence_counts[
    sequence_counts == 3
].index


df_complete = (
    df
    .set_index([
        'File_base',
        'Word'
    ])
    .loc[complete_keys]
    .reset_index()
)


print(
    "Total word sequences:",
    len(sequence_counts)
)

print(
    "Complete sequences:",
    len(complete_keys)
)

print(
    "Incomplete sequences:",
    (sequence_counts != 3).sum()
)

print(
    "Rows after complete-sequence filtering:",
    len(df_complete)
)


# ============================================================
# VERIFY OCCURRENCES
# ============================================================

occurrence_check = (
    df_complete
    .groupby([
        'File_base',
        'Word'
    ])['Occurrence']
    .apply(
        lambda x: sorted(x.tolist())
    )
)

invalid_sequences = occurrence_check[
    occurrence_check.apply(
        lambda x: x != [1, 2, 3]
    )
]


if len(invalid_sequences) > 0:

    raise ValueError(
        "Some sequences do not contain exactly "
        "Occurrence 1, 2, and 3."
    )


print(
    "Occurrence structure:",
    "All sequences contain [1, 2, 3]"
)


# ============================================================
# EXPECTED SIZE CHECK
# ============================================================

n_sequences = len(complete_keys)

expected_rows = n_sequences * 3

if len(df_complete) != expected_rows:

    raise ValueError(
        "Unexpected number of rows after sequence filtering."
    )


print(
    f"Expected rows: {n_sequences} × 3 = {expected_rows}"
)


# ============================================================
# SORT
# ============================================================

df_complete = (
    df_complete
    .sort_values([
        'File_base',
        'Word',
        'Occurrence'
    ])
    .reset_index(drop=True)
)


# ============================================================
# FEATURE SELECTION
#
# Exclude:
#   identifiers
#   labels
#   occurrence index
#
# Occurrence is used ONLY to define temporal order.
# It is NOT an input feature.
# ============================================================

exclude_columns = [
    'File_base',
    'Word',
    'Difficulty_Tag',
    'file_name',
    'Participant',
    'Target',
    'Occurrence'
]


feature_columns = [
    c for c in df_complete.columns
    if c not in exclude_columns
    and pd.api.types.is_numeric_dtype(
        df_complete[c]
    )
]


print("\n=== Feature Selection ===")

print(
    "Number of features:",
    len(feature_columns)
)

print(
    "Features:"
)

for feature in feature_columns:

    print(
        "  -",
        feature
    )


if len(feature_columns) == 0:

    raise ValueError(
        "No numeric predictor features found."
    )


# ============================================================
# CHECK TARGET CONSISTENCY
#
# One word sequence should have one target.
# ============================================================

target_counts = (
    df_complete
    .groupby([
        'File_base',
        'Word'
    ])['Target']
    .nunique()
)


if (target_counts > 1).any():

    raise ValueError(
        "Some word sequences have inconsistent Target values."
    )


# ============================================================
# BUILD SEQUENCES
#
# Each sample:
#
#   Occurrence 1 -> feature vector
#   Occurrence 2 -> feature vector
#   Occurrence 3 -> feature vector
#
# Result:
#
#   X_seq.shape = (N, 3, F)
#   y.shape     = (N,)
#   groups      = (N,)
# ============================================================

print("\n=== Building LSTM Sequences ===")


X_sequences = []

y_sequences = []

groups = []

sequence_ids = []


for (
    file_base,
    word
), group in df_complete.groupby(
    ['File_base', 'Word'],
    sort=False
):

    group = (
        group
        .sort_values('Occurrence')
    )

    X_seq = (
        group[
            feature_columns
        ]
        .to_numpy(
            dtype=np.float32
        )
    )

    y_value = int(
        group['Target'].iloc[0]
    )

    participant = (
        group['Participant']
        .iloc[0]
    )

    X_sequences.append(
        X_seq
    )

    y_sequences.append(
        y_value
    )

    groups.append(
        participant
    )

    sequence_ids.append(
        (file_base, word)
    )


X = np.stack(
    X_sequences
)

y = np.asarray(
    y_sequences,
    dtype=np.int64
)

groups = np.asarray(
    groups
)


# ============================================================
# SHAPE AUDIT
# ============================================================

print("\n=== LSTM Input Shape ===")

print(
    "X shape:",
    X.shape
)

print(
    "y shape:",
    y.shape
)

print(
    "groups shape:",
    groups.shape
)


if X.shape[1] != 3:

    raise ValueError(
        "LSTM input does not contain exactly "
        "3 occurrences."
    )


print(
    f"N sequences = {X.shape[0]}"
)

print(
    f"Occurrences per sequence = {X.shape[1]}"
)

print(
    f"Features per occurrence = {X.shape[2]}"
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\n=== Class Distribution ===")

unique, counts = np.unique(
    y,
    return_counts=True
)

for cls, count in zip(
    unique,
    counts
):

    print(
        f"Class {cls}: {count}"
    )


# ============================================================
# LSTM MODEL
# ============================================================

class LSTMClassifier(
    nn.Module
):

    def __init__(
        self,
        input_size,
        hidden_size=16,
        num_layers=1,
        dropout=0.0
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=(
                dropout
                if num_layers > 1
                else 0.0
            )
        )

        self.fc = nn.Linear(
            hidden_size,
            1
        )


    def forward(
        self,
        x
    ):

        output, (
            hidden,
            cell
        ) = self.lstm(x)

        # Last hidden state
        last_hidden = hidden[-1]

        logits = self.fc(
            last_hidden
        )

        return logits.squeeze(1)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_lstm(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    hidden_size=16,
    num_layers=1,
    dropout=0.0,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE
):

    model = LSTMClassifier(
        input_size=X_train.shape[2],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout
    ).to(DEVICE)


    # --------------------------------------------------------
    # Class weighting
    # --------------------------------------------------------

    n_positive = (
        np.sum(y_train == 1)
    )

    n_negative = (
        np.sum(y_train == 0)
    )


    if n_positive == 0:

        pos_weight_value = 1.0

    else:

        pos_weight_value = (
            n_negative /
            n_positive
        )


    pos_weight = torch.tensor(
        [pos_weight_value],
        dtype=torch.float32,
        device=DEVICE
    )


    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )


    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )


    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = TensorDataset(
        torch.tensor(
            X_train,
            dtype=torch.float32
        ),
        torch.tensor(
            y_train,
            dtype=torch.float32
        )
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )


    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    model.train()

    for epoch in range(
        epochs
    ):

        for (
            batch_X,
            batch_y
        ) in train_loader:

            batch_X = (
                batch_X.to(DEVICE)
            )

            batch_y = (
                batch_y.to(DEVICE)
            )


            optimizer.zero_grad()


            logits = model(
                batch_X
            )


            loss = criterion(
                logits,
                batch_y
            )


            loss.backward()


            optimizer.step()


    return model


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_proba(
    model,
    X_data
):

    model.eval()

    with torch.no_grad():

        X_tensor = torch.tensor(
            X_data,
            dtype=torch.float32
        ).to(DEVICE)

        logits = model(
            X_tensor
        )

        probabilities = (
            torch.sigmoid(
                logits
            )
            .cpu()
            .numpy()
        )

    return probabilities


# ============================================================
# SCALING FUNCTION
#
# IMPORTANT:
# scaler is fitted ONLY on training participants.
#
# LSTM data:
#   (N, 3, F)
#
# Flatten temporarily:
#   (N × 3, F)
#
# Then reshape back.
# ============================================================

def fit_transform_scaler(
    X_train,
    X_other=None
):

    n_train, n_occ, n_features = (
        X_train.shape
    )


    scaler = StandardScaler()


    X_train_flat = (
        X_train
        .reshape(
            -1,
            n_features
        )
    )


    X_train_scaled = (
        scaler
        .fit_transform(
            X_train_flat
        )
        .reshape(
            n_train,
            n_occ,
            n_features
        )
    )


    if X_other is None:

        return (
            X_train_scaled,
            scaler
        )


    n_other = X_other.shape[0]


    X_other_scaled = (
        scaler
        .transform(
            X_other.reshape(
                -1,
                n_features
            )
        )
        .reshape(
            n_other,
            n_occ,
            n_features
        )
    )


    return (
        X_train_scaled,
        X_other_scaled,
        scaler
    )


# ============================================================
# HYPERPARAMETER CONFIGURATIONS
#
# Small configurations are intentional because:
#   N = only ~167 sequences
# ============================================================

MODEL_CONFIGS = {

    "default": {
        "hidden_size": 16,
        "num_layers": 1,
        "dropout": 0.0
    },

    "small": {
        "hidden_size": 8,
        "num_layers": 1,
        "dropout": 0.0
    },

    "large": {
        "hidden_size": 32,
        "num_layers": 1,
        "dropout": 0.0
    }
}


# ============================================================
# OUTER TRAIN / TEST SPLIT: REUSE ML PARTICIPANT MANIFEST
# ============================================================

SPLIT_PATH = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/model/participant_split_buf"
    f"{BUFFER_S}.csv"
)

if not os.path.exists(SPLIT_PATH):
    raise FileNotFoundError(
        f"Shared split manifest not found: {SPLIT_PATH}. "
        "Run the ML script first to create it."
    )

manifest = pd.read_csv(SPLIT_PATH, dtype={"Participant": str})
groups = groups.astype(str)

train_participants = set(
    manifest.loc[manifest["Split"] == "train", "Participant"]
)
test_participants = set(
    manifest.loc[manifest["Split"] == "test", "Participant"]
)

# Keep only sequence samples belonging to the shared participant cohort.
shared_mask = np.isin(groups, list(train_participants | test_participants))
X = X[shared_mask]
y = y[shared_mask]
groups = groups[shared_mask]
sequence_ids = [sid for sid, keep in zip(sequence_ids, shared_mask) if keep]

manifest_participants = train_participants | test_participants
observed_lstm_participants = set(groups.tolist())
missing_lstm = manifest_participants - observed_lstm_participants
if missing_lstm:
    raise ValueError(
        "Manifest participants missing from complete LSTM sequences: "
        f"{sorted(missing_lstm)}"
    )
if train_participants & test_participants:
    raise ValueError("Participant leakage: train/test participant sets overlap.")

train_mask = np.isin(groups, list(train_participants))
test_mask = np.isin(groups, list(test_participants))

X_train_raw = X[train_mask]
X_test_raw = X[test_mask]
y_train = y[train_mask]
y_test = y[test_mask]
groups_train = groups[train_mask]
groups_test = groups[test_mask]

if len(X_train_raw) == 0 or len(X_test_raw) == 0:
    raise ValueError("Shared manifest produced an empty LSTM train or test set.")

print("\n===================================")
print("SHARED OUTER TRAIN / TEST SPLIT")
print("===================================")
print("Training sequences:", len(X_train_raw))
print("Test sequences:", len(X_test_raw))
print("Training participants:", len(np.unique(groups_train)))
print("Test participants:", len(np.unique(groups_test)))
print("Test IDs:", sorted(set(groups_test)))


# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = StratifiedGroupKFold(n_splits=5)


# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

print("\n===================================")
print("HYPERPARAMETER TUNING")
print("===================================")


config_results = []


for config_name, config in MODEL_CONFIGS.items():

    print(
        f"\nTesting configuration: "
        f"{config_name}"
    )


    fold_scores = []


    for fold, (
        curr_train_idx,
        curr_val_idx
    ) in enumerate(
        cv.split(
            X_train_raw,
            y_train,
            groups=groups_train
        ),
        start=1
    ):

        print(
            f"  Fold {fold}/{N_SPLITS}"
        )


        X_curr_train_raw = (
            X_train_raw[
                curr_train_idx
            ]
        )

        X_curr_val_raw = (
            X_train_raw[
                curr_val_idx
            ]
        )

        y_curr_train = (
            y_train[
                curr_train_idx
            ]
        )

        y_curr_val = (
            y_train[
                curr_val_idx
            ]
        )


        # ----------------------------------------------------
        # Scale using training fold ONLY
        # ----------------------------------------------------

        (
            X_curr_train,
            X_curr_val,
            fold_scaler
        ) = fit_transform_scaler(
            X_curr_train_raw,
            X_curr_val_raw
        )


        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        set_seed(RANDOM_STATE)
        model = train_lstm(
            X_curr_train,
            y_curr_train,
            hidden_size=config[
                "hidden_size"
            ],
            num_layers=config[
                "num_layers"
            ],
            dropout=config[
                "dropout"
            ]
        )


        # ----------------------------------------------------
        # Validation prediction
        # ----------------------------------------------------

        val_prob = predict_proba(
            model,
            X_curr_val
        )


        val_pred = (
            val_prob >= 0.5
        ).astype(int)


        fold_accuracy = (
            accuracy_score(
                y_curr_val,
                val_pred
            )
        )


        fold_scores.append(
            fold_accuracy
        )


        print(
            f"    Accuracy: "
            f"{fold_accuracy:.4f}"
        )


    mean_accuracy = np.mean(
        fold_scores
    )

    std_accuracy = np.std(
        fold_scores
    )


    config_results.append({

        "Configuration":
            config_name,

        "CV_Accuracy_0.5":
            mean_accuracy,

        "CV_SD":
            std_accuracy
    })


    print(
        f"  Mean CV accuracy: "
        f"{mean_accuracy:.4f}"
    )

    print(
        f"  CV SD: "
        f"{std_accuracy:.4f}"
    )


# ============================================================
# SELECT BEST CONFIGURATION
# ============================================================

config_results_df = pd.DataFrame(
    config_results
)


best_config_name = (
    config_results_df
    .sort_values(
        "CV_Accuracy_0.5",
        ascending=False
    )
    .iloc[0][
        "Configuration"
    ]
)


best_config = (
    MODEL_CONFIGS[
        best_config_name
    ]
)


print("\n===================================")
print("BEST CONFIGURATION")
print("===================================")

print(
    best_config_name
)

print(
    best_config
)


config_results_df.to_csv(
    os.path.join(
        OUT_DIR,
        "LSTM_configuration_results.csv"
    ),
    index=False
)


# ============================================================
# OOF PREDICTIONS
#
# Same principle as original model:
# use out-of-fold predictions from training participants
# to determine the best classification threshold.
# ============================================================

print("\n===================================")
print("OOF PREDICTIONS")
print("===================================")


oof_prob = np.zeros(
    len(y_train)
)


for fold, (
    curr_train_idx,
    curr_val_idx
) in enumerate(
    cv.split(
        X_train_raw,
        y_train,
        groups=groups_train
    ),
    start=1
):

    print(
        f"OOF Fold {fold}/{N_SPLITS}"
    )


    X_curr_train_raw = (
        X_train_raw[
            curr_train_idx
        ]
    )

    X_curr_val_raw = (
        X_train_raw[
            curr_val_idx
        ]
    )

    y_curr_train = (
        y_train[
            curr_train_idx
        ]
    )


    (
        X_curr_train,
        X_curr_val,
        fold_scaler
    ) = fit_transform_scaler(
        X_curr_train_raw,
        X_curr_val_raw
    )


    set_seed(RANDOM_STATE)
    model = train_lstm(
        X_curr_train,
        y_curr_train,
        hidden_size=best_config[
            "hidden_size"
        ],
        num_layers=best_config[
            "num_layers"
        ],
        dropout=best_config[
            "dropout"
        ]
    )


    curr_prob = predict_proba(
        model,
        X_curr_val
    )


    oof_prob[
        curr_val_idx
    ] = curr_prob


# ============================================================
# OOF ACCURACY AT 0.5
# ============================================================

oof_pred_05 = (
    oof_prob >= 0.5
).astype(int)


oof_accuracy_05 = (
    accuracy_score(
        y_train,
        oof_pred_05
    )
)


print(
    "\nOOF Accuracy @ 0.5:",
    f"{oof_accuracy_05:.4f}"
)


# ============================================================
# THRESHOLD OPTIMIZATION
#
# Same range as original model.
# ============================================================

thresholds = np.arange(
    0.10,
    0.91,
    0.01
)


threshold_results = []


for threshold in thresholds:

    pred = (
        oof_prob >= threshold
    ).astype(int)


    accuracy = (
        accuracy_score(
            y_train,
            pred
        )
    )


    threshold_results.append({

        "Threshold":
            threshold,

        "Accuracy":
            accuracy
    })


threshold_results_df = pd.DataFrame(
    threshold_results
)


best_threshold_row = (
    threshold_results_df
    .sort_values(
        "Accuracy",
        ascending=False
    )
    .iloc[0]
)


best_threshold = (
    best_threshold_row[
        "Threshold"
    ]
)


best_oof_accuracy = (
    best_threshold_row[
        "Accuracy"
    ]
)


print(
    "Best threshold:",
    f"{best_threshold:.2f}"
)

print(
    "OOF best accuracy:",
    f"{best_oof_accuracy:.4f}"
)


threshold_results_df.to_csv(
    os.path.join(
        OUT_DIR,
        "LSTM_threshold_results.csv"
    ),
    index=False
)


# ============================================================
# FINAL MODEL
#
# Fit scaler ONLY on the entire training participants.
# Then transform held-out test participants.
# ============================================================

print("\n===================================")
print("FINAL MODEL")
print("===================================")


(
    X_train,
    X_test,
    final_scaler
) = fit_transform_scaler(
    X_train_raw,
    X_test_raw
)


set_seed(RANDOM_STATE)
final_model = train_lstm(
    X_train,
    y_train,
    hidden_size=best_config[
        "hidden_size"
    ],
    num_layers=best_config[
        "num_layers"
    ],
    dropout=best_config[
        "dropout"
    ]
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

test_prob = predict_proba(
    final_model,
    X_test
)


test_pred_05 = (
    test_prob >= 0.5
).astype(int)


test_pred_best = (
    test_prob >= best_threshold
).astype(int)


# ============================================================
# TEST METRICS
# ============================================================

test_accuracy_05 = (
    accuracy_score(
        y_test,
        test_pred_05
    )
)


test_accuracy_best = (
    accuracy_score(
        y_test,
        test_pred_best
    )
)


if len(
    np.unique(y_test)
) == 2:

    test_auc = (
        roc_auc_score(
            y_test,
            test_prob
        )
    )

else:

    test_auc = np.nan

    print(
        "\n⚠️ Test set contains "
        "only one class; AUC unavailable."
    )


#
# ============================================================
# CONFUSION MATRIX (Threshold = 0.5)
# ============================================================

cm = confusion_matrix(
    y_test,
    test_pred_05,
    labels=[0, 1]
)

print("\nConfusion Matrix @ 0.5:")
print(cm)

# Use the same figure size and resolution for all models
fig, ax = plt.subplots(figsize=(5, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    annot_kws={
        "size": 26,
        "weight": "bold"
    },
    cmap="Blues",
    xticklabels=["Low", "High"],
    yticklabels=["Low", "High"],
    cbar_kws={"ticks": [0, 5, 10, 15, 20]},
    cbar=True,
    square=True,
    ax=ax
)

# Axis labels
ax.set_xlabel("Predicted", fontsize=16)
ax.set_ylabel("Actual", fontsize=16)

# Tick labels
ax.tick_params(axis="both", labelsize=16)

# Colorbar font size
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=16)

# Keep the layout consistent
fig.tight_layout(pad=1.0)

# Save at 300 DPI, using a fixed canvas size
fig.savefig(
    os.path.join(
        OUT_DIR,
        "confusion_matrix_LSTM.png"  # Change to GRU for the GRU script
    ),
    dpi=300,
    facecolor="white"
)

plt.close(fig)

# ============================================================
# ROC CURVE
# ============================================================

if len(
    np.unique(y_test)
) == 2:

    fpr, tpr, roc_thresholds = (
        roc_curve(
            y_test,
            test_prob
        )
    )


    plt.figure(
        figsize=(6, 5)
    )


    plt.plot(
        fpr,
        tpr,
        label=(
            f"LSTM "
            f"(AUC = {test_auc:.3f})"
        )
    )


    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )


    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "LSTM ROC Curve"
    )

    plt.legend()


    plt.tight_layout()


    plt.savefig(
        os.path.join(
            OUT_DIR,
            "GRU_ROC_curve.png"
        ),
        dpi=300
    )


    plt.close()


# ============================================================
# SAVE RESULTS
#
# Same main columns as original tree models
# ============================================================

results = pd.DataFrame([{

    "Model":
        "LSTM",

    "Best_Configuration":
        best_config_name,

    "CV_Accuracy_0.5":
        config_results_df
        .loc[
            config_results_df[
                "Configuration"
            ] == best_config_name,
            "CV_Accuracy_0.5"
        ]
        .iloc[0],

    "CV_SD":
        config_results_df
        .loc[
            config_results_df[
                "Configuration"
            ] == best_config_name,
            "CV_SD"
        ]
        .iloc[0],

    "OOF_Best_Accuracy":
        best_oof_accuracy,

    "Best_Threshold":
        best_threshold,

    "Test_Accuracy_0.5":
        test_accuracy_05,

    "Test_Accuracy_Best_Threshold":
        test_accuracy_best,

    "AUC":
        test_auc

}])


results.to_csv(
    os.path.join(
        OUT_DIR,
        "LSTM_model_results.csv"
    ),
    index=False
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

test_sequence_ids = [sid for sid, keep in zip(sequence_ids, test_mask) if keep]
test_output = pd.DataFrame({

    "File_base": [sid[0] for sid in test_sequence_ids],
    "Word": [sid[1] for sid in test_sequence_ids],

    "Participant":
        groups_test,

    "Target":
        y_test,

    "Probability":
        test_prob,

    "Prediction_0.5":
        test_pred_05,

    "Prediction_Best_Threshold":
        test_pred_best

})


test_output.to_csv(
    os.path.join(
        OUT_DIR,
        "LSTM_test_predictions.csv"
    ),
    index=False
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

torch.save(
    {
        "model_state_dict":
            final_model.state_dict(),

        "feature_columns":
            feature_columns,

        "best_configuration":
            best_config,

        "best_threshold":
            best_threshold,

        "buffer":
            BUFFER_S,

        "random_state":
            RANDOM_STATE

    },
    os.path.join(
        OUT_DIR,
        "LSTM_final_model.pt"
    )
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n===================================")
print("LSTM COMPLETE")
print("===================================")

print(
    "Complete sequences:",
    n_sequences
)

print(
    "Occurrence rows used:",
    len(df_complete)
)

print(
    "Input shape:",
    X.shape
)

print(
    "Best configuration:",
    best_config_name
)

print(
    "OOF accuracy @ 0.5:",
    f"{oof_accuracy_05:.4f}"
)

print(
    "OOF best accuracy:",
    f"{best_oof_accuracy:.4f}"
)

print(
    "Best threshold:",
    f"{best_threshold:.2f}"
)

print(
    "Test accuracy @ 0.5:",
    f"{test_accuracy_05:.4f}"
)

print(
    "Test accuracy @ best threshold:",
    f"{test_accuracy_best:.4f}"
)

print(
    "Test AUC:",
    (
        f"{test_auc:.4f}"
        if not np.isnan(test_auc)
        else "NaN"
    )
)

print(
    "\nResults saved to:"
)

print(
    OUT_DIR
)

