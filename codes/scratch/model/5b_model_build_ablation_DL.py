# ============================================================
# model_build_ablation_DL.py
#
# Ablation study for the original LSTM and GRU sequence models.
# Uses the same sequence construction, participant-level split,
# grouped CV, scaling, class weighting, training settings, and
# OOF threshold optimization as the original DL scripts.
#
# Ablation conditions:
#   Full
#   No Basic gaze
#   No HAAR
#   No CCF
#   No Contextual
#
# Each condition removes one feature group from the full model.
# Hyperparameters are fixed to the best configuration selected
# by the corresponding original LSTM/GRU model script.
# ============================================================

import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
import os
import random
import warnings
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")

# ============================================================
# SETTINGS — align these paths with your project
# ============================================================

BUFFER_S = 1.0
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.001

PROJECT_ROOT = (
    THESIS_DIR + "/"
    "thesis_codes"
)

PATH_DATA = os.path.join(
    PROJECT_ROOT,
    "outputs/model/data_prep_lstm/ccf_feature_haar",
    f"master_lstm_full_info_{BUFFER_S}.csv"
)

RESULTS_ROOT = os.path.join(
    PROJECT_ROOT,
    "outputs/model/results/ccf_feature_haar"
)

LSTM_RESULTS_DIR = os.path.join(
    RESULTS_ROOT, "model_build_lstm", f"buf{BUFFER_S}_tuning"
)
GRU_RESULTS_DIR = os.path.join(
    RESULTS_ROOT, "model_build_gru", f"buf{BUFFER_S}_tuning"
)

OUT_DIR = os.path.join(
    RESULTS_ROOT, "model_build_ablation_DL", f"buf{BUFFER_S}"
)
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Feature groups match the original data-preparation/ML ablation definitions.
BASIC_GAZE_FEATURES = [
    "mean_fix_dur",
    "median_fix_dur",
    "max_fix_dur",
    "median_sac_amp",
    "std_sac_amp",
    "std_fix_dur",
    "Valid_Occurrences",
]
HAAR_FEATURES = [
    "Head_Hit_Rate",
    "Head_Dwell_Proportion",
    "Human_Hit_Rate",
]
CCF_FEATURES = ["Peak Rho", "Has_Synchrony"]
CONTEXTUAL_FEATURES = [
    "Session_order",
    "Difficulty_Code",
    "Story_kasteel",
    "Story_piraat",
    "Story_stad",
    "Condition_complex",
    "Condition_simpel",
]

ABLATIONS = {
    "Full": [],
    "No Basic gaze": BASIC_GAZE_FEATURES,
    "No HAAR": HAAR_FEATURES,
    "No CCF": CCF_FEATURES,
    "No Contextual": CONTEXTUAL_FEATURES,
}

EXCLUDE_COLUMNS = {
    "File_base", "Word", "Difficulty_Tag", "file_name",
    "Participant", "Target", "Occurrence"
}

# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(RANDOM_STATE)

# ============================================================
# MODELS
# ============================================================

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=16, num_layers=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.fc(hidden[-1]).squeeze(1)


class GRUClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=16, num_layers=1, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, hidden = self.gru(x)
        return self.fc(hidden[-1]).squeeze(1)


def train_model(model_name, X_train, y_train, config):
    model_cls = LSTMClassifier if model_name == "LSTM" else GRUClassifier
    model = model_cls(
        input_size=X_train.shape[2],
        hidden_size=int(config["hidden_size"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
    ).to(DEVICE)

    n_positive = int(np.sum(y_train == 1))
    n_negative = int(np.sum(y_train == 0))
    pos_weight_value = n_negative / n_positive if n_positive > 0 else 1.0
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for _ in range(EPOCHS):
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
    return model


def predict_proba(model, X_data):
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_data, dtype=torch.float32, device=DEVICE)
        return torch.sigmoid(model(X_tensor)).cpu().numpy()


def scale_sequences(X_train_raw, X_other_raw=None):
    """Fit StandardScaler on training sequences only, as in original DL scripts."""
    n_train, n_occ, n_features = X_train_raw.shape
    scaler = StandardScaler()
    X_train = scaler.fit_transform(
        X_train_raw.reshape(-1, n_features)
    ).reshape(n_train, n_occ, n_features)

    if X_other_raw is None:
        return X_train, scaler

    n_other = X_other_raw.shape[0]
    X_other = scaler.transform(
        X_other_raw.reshape(-1, n_features)
    ).reshape(n_other, n_occ, n_features)
    return X_train, X_other, scaler


# ============================================================
# LOAD ORIGINAL BEST CONFIGURATION
# ============================================================

def load_best_config(model_name):
    model_dir = LSTM_RESULTS_DIR if model_name == "LSTM" else GRU_RESULTS_DIR
    result_path = os.path.join(model_dir, f"{model_name}_model_results.csv")
    if not os.path.exists(result_path):
        raise FileNotFoundError(
            f"Cannot find {result_path}. Run the original {model_name} script first "
            "or update the path in this ablation script."
        )

    result_df = pd.read_csv(result_path)
    if result_df.empty or "Best_Configuration" not in result_df.columns:
        raise ValueError(f"Invalid model results file: {result_path}")

    config_name = str(result_df.iloc[0]["Best_Configuration"])
    config_map = {
        "default": {"hidden_size": 16, "num_layers": 1, "dropout": 0.0},
        "small": {"hidden_size": 8, "num_layers": 1, "dropout": 0.0},
        "large": {"hidden_size": 32, "num_layers": 1, "dropout": 0.0},
    }
    if config_name not in config_map:
        raise ValueError(f"Unknown {model_name} configuration: {config_name}")
    return config_name, deepcopy(config_map[config_name])


# ============================================================
# LOAD AND BUILD COMPLETE SEQUENCES — same unit as original DL
# ============================================================

print("=" * 72)
print("DL ABLATION STUDY")
print("=" * 72)
print("Device:", DEVICE)
print("Data:", PATH_DATA)
print("Output:", OUT_DIR)

df = pd.read_csv(PATH_DATA)
required = ["File_base", "Word", "Participant", "Occurrence", "Target"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

sequence_counts = df.groupby(["File_base", "Word"])["Occurrence"].nunique()
complete_keys = sequence_counts[sequence_counts == 3].index
df_complete = (
    df.set_index(["File_base", "Word"])
      .loc[complete_keys]
      .reset_index()
      .sort_values(["File_base", "Word", "Occurrence"])
      .reset_index(drop=True)
)

occurrence_check = df_complete.groupby(["File_base", "Word"])["Occurrence"].apply(
    lambda x: sorted(x.tolist())
)
if not occurrence_check.apply(lambda x: x == [1, 2, 3]).all():
    raise ValueError("At least one retained sequence does not contain [1, 2, 3].")

# Preserve the exact feature inclusion logic used in the original DL scripts.
all_feature_columns = [
    c for c in df_complete.columns
    if c not in EXCLUDE_COLUMNS and pd.api.types.is_numeric_dtype(df_complete[c])
]
if not all_feature_columns:
    raise ValueError("No numeric predictor features found.")

X_sequences, y_sequences, groups, sequence_ids = [], [], [], []
for (file_base, word), group in df_complete.groupby(["File_base", "Word"], sort=False):
    group = group.sort_values("Occurrence")
    if group["Target"].nunique() != 1:
        raise ValueError(f"Inconsistent Target for sequence {(file_base, word)}")
    X_sequences.append(group[all_feature_columns].to_numpy(dtype=np.float32))
    y_sequences.append(int(group["Target"].iloc[0]))
    groups.append(group["Participant"].iloc[0])
    sequence_ids.append((file_base, word))

X_all = np.stack(X_sequences)
y_all = np.asarray(y_sequences, dtype=np.int64)
groups_all = np.asarray(groups)

print(f"Complete sequences: {len(X_all)}")
print(f"Sequence tensor shape: {X_all.shape}")
print(f"Unique participants: {len(np.unique(groups_all))}")
print(f"All numeric predictors ({len(all_feature_columns)}): {all_feature_columns}")

# Report features not found rather than silently changing group definitions.
for group_name, feature_list in [
    ("Basic gaze", BASIC_GAZE_FEATURES),
    ("HAAR", HAAR_FEATURES),
    ("CCF", CCF_FEATURES),
    ("Contextual", CONTEXTUAL_FEATURES),
]:
    missing_features = [f for f in feature_list if f not in all_feature_columns]
    if missing_features:
        print(f"NOTE: {group_name} features absent from data and therefore not removed: {missing_features}")

# One fixed participant-level outer split, reused for every model/ablation.
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(X_all, y_all, groups=groups_all))

X_train_all, X_test_all = X_all[train_idx], X_all[test_idx]
y_train, y_test = y_all[train_idx], y_all[test_idx]
groups_train, groups_test = groups_all[train_idx], groups_all[test_idx]

print(f"Outer train sequences: {len(train_idx)}; participants: {len(np.unique(groups_train))}")
print(f"Outer test sequences:  {len(test_idx)}; participants: {len(np.unique(groups_test))}")

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
)

# ============================================================
# RUN ONE MODEL × ONE ABLATION CONDITION
# ============================================================

def run_condition(model_name, config_name, config, condition, removed_features):
    excluded = set(removed_features)
    feature_columns = [f for f in all_feature_columns if f not in excluded]
    if not feature_columns:
        raise ValueError(f"No features remain for {condition}")

    feature_indices = [all_feature_columns.index(f) for f in feature_columns]
    X_train_raw = X_train_all[:, :, feature_indices]
    X_test_raw = X_test_all[:, :, feature_indices]

    print(f"\n[{model_name}] {condition}: {len(feature_columns)} features")
    print("  Removed:", removed_features if removed_features else "None")

    # OOF probabilities from training participants; same grouped folds for all conditions.
    oof_prob = np.zeros(len(y_train), dtype=float)
    fold_accuracies = []
    fold_aucs = []

    for fold, (fit_idx, val_idx) in enumerate(
        cv.split(X_train_raw, y_train, groups=groups_train), start=1
    ):
        set_seed(RANDOM_STATE + fold)
        X_fit, X_val, _ = scale_sequences(X_train_raw[fit_idx], X_train_raw[val_idx])
        model = train_model(model_name, X_fit, y_train[fit_idx], config)
        val_prob = predict_proba(model, X_val)
        oof_prob[val_idx] = val_prob

        val_pred = (val_prob >= 0.5).astype(int)
        fold_accuracies.append(accuracy_score(y_train[val_idx], val_pred))
        if len(np.unique(y_train[val_idx])) == 2:
            fold_aucs.append(roc_auc_score(y_train[val_idx], val_prob))

        print(
            f"  CV fold {fold}/{N_SPLITS}: "
            f"accuracy={fold_accuracies[-1]:.4f}"
        )

    cv_accuracy = float(np.mean(fold_accuracies))
    cv_sd = float(np.std(fold_accuracies))
    cv_auc = float(np.mean(fold_aucs)) if fold_aucs else np.nan

    # Match original DL script: select threshold by OOF accuracy.
    thresholds = np.arange(0.10, 0.91, 0.01)
    threshold_scores = [
        accuracy_score(y_train, (oof_prob >= threshold).astype(int))
        for threshold in thresholds
    ]
    best_idx = int(np.argmax(threshold_scores))
    best_threshold = float(thresholds[best_idx])
    oof_best_accuracy = float(threshold_scores[best_idx])
    oof_accuracy_05 = float(accuracy_score(y_train, (oof_prob >= 0.5).astype(int)))

    # Fit final model using all outer-training participants.
    set_seed(RANDOM_STATE)
    X_train_scaled, X_test_scaled, _ = scale_sequences(X_train_raw, X_test_raw)
    final_model = train_model(model_name, X_train_scaled, y_train, config)
    test_prob = predict_proba(final_model, X_test_scaled)
    test_pred_05 = (test_prob >= 0.5).astype(int)
    test_pred_best = (test_prob >= best_threshold).astype(int)

    test_acc_05 = float(accuracy_score(y_test, test_pred_05))
    test_acc_best = float(accuracy_score(y_test, test_pred_best))
    test_auc = float(roc_auc_score(y_test, test_prob)) if len(np.unique(y_test)) == 2 else np.nan
    cm = confusion_matrix(y_test, test_pred_best, labels=[0, 1])

    # Save predictions and confusion matrix per experiment.
    safe_condition = condition.lower().replace(" ", "_")
    pred_df = pd.DataFrame({
        "Participant": groups_test,
        "Target": y_test,
        "Probability": test_prob,
        "Prediction_0.5": test_pred_05,
        "Prediction_Best_Threshold": test_pred_best,
    })
    pred_df.to_csv(
        os.path.join(OUT_DIR, f"{model_name}_{safe_condition}_test_predictions.csv"),
        index=False,
    )
    pd.DataFrame(
        cm, index=["Actual_0", "Actual_1"], columns=["Predicted_0", "Predicted_1"]
    ).to_csv(os.path.join(OUT_DIR, f"{model_name}_{safe_condition}_confusion_matrix.csv"))

    return {
        "Model": model_name,
        "Ablation": condition,
        "Best_Configuration": config_name,
        "N_Features": len(feature_columns),
        "Removed_Features": "; ".join(removed_features),
        "CV_Accuracy_0.5": cv_accuracy,
        "CV_SD": cv_sd,
        "CV_AUC_Mean": cv_auc,
        "OOF_Accuracy_0.5": oof_accuracy_05,
        "OOF_Best_Accuracy": oof_best_accuracy,
        "Best_Threshold": best_threshold,
        "Test_Accuracy_0.5": test_acc_05,
        "Test_Accuracy_Best_Threshold": test_acc_best,
        "Test_AUC": test_auc,
    }


# ============================================================
# MAIN
# ============================================================

all_results = []
for model_name in ["LSTM", "GRU"]:
    config_name, config = load_best_config(model_name)
    print(f"\n{'=' * 72}\n{model_name}: fixed original best config = {config_name} {config}\n{'=' * 72}")

    for condition, removed_features in ABLATIONS.items():
        result = run_condition(
            model_name=model_name,
            config_name=config_name,
            config=config,
            condition=condition,
            removed_features=removed_features,
        )
        all_results.append(result)
        print(
            f"  RESULT: CV Acc={result['CV_Accuracy_0.5']:.4f}, "
            f"Test Acc@0.5={result['Test_Accuracy_0.5']:.4f}, "
            f"Test AUC={result['Test_AUC']:.4f}"
        )

results_df = pd.DataFrame(all_results)
results_path = os.path.join(OUT_DIR, "DL_ablation_results.csv")
results_df.to_csv(results_path, index=False)

# Difference from Full condition within each model; positive means improvement.
comparison_rows = []
for model_name in ["LSTM", "GRU"]:
    model_df = results_df[results_df["Model"] == model_name].set_index("Ablation")
    full = model_df.loc["Full"]
    for condition in ABLATIONS:
        row = model_df.loc[condition]
        comparison_rows.append({
            "Model": model_name,
            "Ablation": condition,
            "Test_AUC": row["Test_AUC"],
            "Delta_Test_AUC_vs_Full": row["Test_AUC"] - full["Test_AUC"],
            "Test_Accuracy_0.5": row["Test_Accuracy_0.5"],
            "Delta_Test_Accuracy_0.5_vs_Full": row["Test_Accuracy_0.5"] - full["Test_Accuracy_0.5"],
            "Test_Accuracy_Best_Threshold": row["Test_Accuracy_Best_Threshold"],
            "Delta_Test_Accuracy_Best_vs_Full": row["Test_Accuracy_Best_Threshold"] - full["Test_Accuracy_Best_Threshold"],
        })

comparison_df = pd.DataFrame(comparison_rows)
comparison_path = os.path.join(OUT_DIR, "DL_ablation_deltas_vs_full.csv")
comparison_df.to_csv(comparison_path, index=False)

print("\n" + "=" * 72)
print("DL ABLATION COMPLETE")
print("=" * 72)
print(results_df[[
    "Model", "Ablation", "CV_Accuracy_0.5",
    "Test_Accuracy_0.5", "Test_Accuracy_Best_Threshold", "Test_AUC"
]].to_string(index=False))
print("\nSaved:")
print(results_path)
print(comparison_path)
print("\nImportant: this script fixes each DL model's best full-feature configuration across all ablations.")
print("It does not retune hyperparameters separately for each reduced feature set.")
