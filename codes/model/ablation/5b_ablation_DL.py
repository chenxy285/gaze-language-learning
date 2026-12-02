# ============================================================
# ablation_study_lstm_gru.py
#
# Ablation study for LSTM and GRU word-learning sequence models.
# Metrics: Test Accuracy (@ 0.5) and Test ROC-AUC.
#
# Feature groups removed one at a time:
#   - Basic gaze
#   - AOI allocation (HAAR)
#   - Gaze--gesture synchrony (CCF)
#   - Contextual
#
# The script reuses the shared participant split and the best
# full-model configuration saved by the corresponding model script.
# ============================================================

import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
import os
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

# -------------------------
# Settings
# -------------------------
BUFFER_S = 1.0
RANDOM_STATE = 42
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/model"
)
DATA_PATH = os.path.join(
    ROOT, "data_prep_lstm", "ccf_feature_haar",
    f"master_lstm_full_info_{BUFFER_S}.csv"
)
SPLIT_PATH = os.path.join(ROOT, f"participant_split_buf{BUFFER_S}.csv")

RESULTS_ROOT = os.path.join(
    ROOT, "results", "ccf_feature_haar", "ablation"
)
OUTPUT_DIR = os.path.join(
    RESULTS_ROOT,
    f"buf{BUFFER_S}_ablation_dl"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_CONFIGS = {
    "default": {"hidden_size": 16, "num_layers": 1, "dropout": 0.0},
    "small":   {"hidden_size": 8,  "num_layers": 1, "dropout": 0.0},
    "large":   {"hidden_size": 32, "num_layers": 1, "dropout": 0.0},
}

EXCLUDE_COLUMNS = {
    "File_base", "Word", "Difficulty_Tag", "file_name",
    "Participant", "Target", "Occurrence"
}

def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# -------------------------
# Model
# -------------------------
class SequenceClassifier(nn.Module):
    def __init__(self, model_type, input_size, hidden_size=16,
                 num_layers=1, dropout=0.0):
        super().__init__()
        self.model_type = model_type.upper()
        rnn_cls = nn.LSTM if self.model_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        if self.model_type == "LSTM":
            _, (hidden, _) = self.rnn(x)
        else:
            _, hidden = self.rnn(x)
        return self.fc(hidden[-1]).squeeze(1)

def fit_transform_scaler(X_train, X_test):
    n_train, n_occ, n_features = X_train.shape
    n_test = X_test.shape[0]
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(
        X_train.reshape(-1, n_features)
    ).reshape(n_train, n_occ, n_features)
    X_test_scaled = scaler.transform(
        X_test.reshape(-1, n_features)
    ).reshape(n_test, n_occ, n_features)
    return X_train_scaled.astype(np.float32), X_test_scaled.astype(np.float32)

def train_model(model_type, X_train, y_train, config):
    model = SequenceClassifier(
        model_type=model_type,
        input_size=X_train.shape[2],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(DEVICE)

    n_positive = int(np.sum(y_train == 1))
    n_negative = int(np.sum(y_train == 0))
    pos_weight_value = n_negative / n_positive if n_positive else 1.0
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=DEVICE)
    )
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
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
    return model

def predict_probabilities(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32).to(DEVICE))
        return torch.sigmoid(logits).cpu().numpy()

# -------------------------
# Feature-group assignment
# -------------------------
def feature_group(feature_name):
    """Return the ablation group for a feature name; None if unmatched."""
    name = str(feature_name).lower()

    # Context variables
    if (
        "session_order" in name
        or "difficulty_code" in name
        or name.startswith("story_")
        or name.startswith("condition_")
        or "background" in name
        or "session" in name
        or "difficulty" in name
    ):
        return "Contextual"

    # Gaze--gesture cross-correlation / synchrony
    if (
        "peak rho" in name
        or "peak_rho" in name
        or "has_synchrony" in name
        or "synchrony" in name
        or name == "ccf"
        or "cross_correlation" in name
    ):
        return "Gaze--gesture synchrony"

    # AOI / human-part allocation (Sapiens/HAAR-derived features)
    if (
        "hit_rate" in name
        or "dwell_proportion" in name
        or "aoi" in name
        or "head_" in name
        or "hand_" in name
        or "body_" in name
        or "human_" in name
        or "haar" in name
    ):
        return "AOI allocation"

    # Basic gaze features. Keep this last to avoid swallowing the
    # more specific contextual, AOI, and synchrony features above.
    basic_tokens = (
        "fix", "sac", "saccade", "gaze", "valid_occurrences",
        "valid_occurrence", "duration", "amplitude", "dispersion",
        "velocity", "pupil", "blink"
    )
    if any(token in name for token in basic_tokens):
        return "Basic gaze"

    return None

def load_best_config(model_type):
    model_dir = os.path.join(
        OUTPUTS_DIR + '/model/results/ccf_feature_haar/dl_full',
        "model_build_lstm" if model_type == "LSTM" else "model_build_gru",
        f"buf{BUFFER_S}_tuning",
    )
    result_path = os.path.join(model_dir, f"{model_type}_model_results.csv")
    if not os.path.exists(result_path):
        raise FileNotFoundError(
            f"Could not find {result_path}. Run the full {model_type} model first "
            "so the ablation uses its selected configuration."
        )
    results = pd.read_csv(result_path)
    config_name = str(results.loc[0, "Best_Configuration"])
    if config_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown saved {model_type} configuration: {config_name}")
    return config_name, MODEL_CONFIGS[config_name]

# -------------------------
# Build complete 3-occurrence sequences
# -------------------------
print("Device:", DEVICE)
print("Loading:", DATA_PATH)
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(DATA_PATH)
if not os.path.exists(SPLIT_PATH):
    raise FileNotFoundError(
        f"Shared split manifest not found: {SPLIT_PATH}. Run the ML script first."
    )

df = pd.read_csv(DATA_PATH)
required = ["File_base", "Word", "Participant", "Occurrence", "Target"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

counts = df.groupby(["File_base", "Word"])["Occurrence"].nunique()
complete_keys = counts[counts == 3].index
df_complete = (
    df.set_index(["File_base", "Word"])
      .loc[complete_keys]
      .reset_index()
      .sort_values(["File_base", "Word", "Occurrence"])
      .reset_index(drop=True)
)

check = df_complete.groupby(["File_base", "Word"])["Occurrence"].apply(
    lambda x: sorted(x.tolist())
)
if not check.apply(lambda x: x == [1, 2, 3]).all():
    raise ValueError("Some retained sequences do not contain occurrences [1, 2, 3].")

feature_columns = [
    c for c in df_complete.columns
    if c not in EXCLUDE_COLUMNS and pd.api.types.is_numeric_dtype(df_complete[c])
]
if not feature_columns:
    raise ValueError("No numeric predictor features found.")

target_counts = df_complete.groupby(["File_base", "Word"])["Target"].nunique()
if (target_counts > 1).any():
    raise ValueError("Some sequences have inconsistent Target values.")

X_list, y_list, groups_list, sequence_ids = [], [], [], []
for (file_base, word), group in df_complete.groupby(["File_base", "Word"], sort=False):
    group = group.sort_values("Occurrence")
    X_list.append(group[feature_columns].to_numpy(dtype=np.float32))
    y_list.append(int(group["Target"].iloc[0]))
    groups_list.append(str(group["Participant"].iloc[0]))
    sequence_ids.append((file_base, word))

X = np.stack(X_list)
y = np.asarray(y_list, dtype=np.int64)
groups = np.asarray(groups_list, dtype=str)

# Read the same participant-level train/test manifest as the full models.
manifest = pd.read_csv(SPLIT_PATH, dtype={"Participant": str})
train_participants = set(manifest.loc[manifest["Split"] == "train", "Participant"])
test_participants = set(manifest.loc[manifest["Split"] == "test", "Participant"])
if train_participants & test_participants:
    raise ValueError("Participant leakage: train/test participant sets overlap.")

shared_participants = train_participants | test_participants
keep = np.isin(groups, list(shared_participants))
X, y, groups = X[keep], y[keep], groups[keep]
sequence_ids = [sid for sid, use in zip(sequence_ids, keep) if use]

missing_participants = shared_participants - set(groups.tolist())
if missing_participants:
    raise ValueError(
        "Participants from the shared manifest have no complete sequences: "
        f"{sorted(missing_participants)}"
    )

train_mask = np.isin(groups, list(train_participants))
test_mask = np.isin(groups, list(test_participants))
X_train_full, X_test_full = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

print(f"Complete sequences: {len(X)}")
print(f"Train sequences: {len(y_train)}; test sequences: {len(y_test)}")
print(f"Train participants: {len(train_participants)}; test participants: {len(test_participants)}")
print("Test class counts:", dict(zip(*np.unique(y_test, return_counts=True))))

# Assign every input feature to one of the four groups.
feature_groups = {name: feature_group(name) for name in feature_columns}
unassigned = [name for name, group_name in feature_groups.items() if group_name is None]
for group_name in ["Basic gaze", "AOI allocation", "Gaze--gesture synchrony", "Contextual"]:
    names = [name for name, assigned in feature_groups.items() if assigned == group_name]
    print(f"\n{group_name} ({len(names)} features): {names}")

if unassigned:
    print("\nWARNING: These features were not assigned to an ablation group:")
    for name in unassigned:
        print("  -", name)
    raise ValueError(
        "Please extend feature_group() to classify every numeric predictor before "
        "running the ablation, so no feature is silently omitted from all ablations."
    )

ABLATIONS = [
    ("Full model", None),
    ("No Basic gaze", "Basic gaze"),
    ("No AOI allocation", "AOI allocation"),
    ("No Gaze--gesture synchrony", "Gaze--gesture synchrony"),
    ("No Contextual", "Contextual"),
]

all_results = []

for model_type in ["LSTM", "GRU"]:
    config_name, config = load_best_config(model_type)
    print(f"\n{'=' * 60}\n{model_type}: using full-model configuration '{config_name}'\n{'=' * 60}")

    for condition, removed_group in ABLATIONS:
        selected_features = [
            name for name in feature_columns
            if removed_group is None or feature_groups[name] != removed_group
        ]
        if not selected_features:
            raise ValueError(f"No features remain for {model_type}, condition={condition}")

        selected_indices = [feature_columns.index(name) for name in selected_features]
        X_train_raw = X_train_full[:, :, selected_indices]
        X_test_raw = X_test_full[:, :, selected_indices]

        X_train_scaled, X_test_scaled = fit_transform_scaler(X_train_raw, X_test_raw)
        set_seed(RANDOM_STATE)
        model = train_model(model_type, X_train_scaled, y_train, config)
        test_prob = predict_probabilities(model, X_test_scaled)
        test_pred = (test_prob >= 0.5).astype(int)

        test_accuracy = accuracy_score(y_test, test_pred)
        test_auc = (
            roc_auc_score(y_test, test_prob)
            if len(np.unique(y_test)) == 2 else np.nan
        )

        all_results.append({
            "Model": model_type,
            "Configuration": config_name,
            "Condition": condition,
            "Removed_Feature_Group": removed_group or "None",
            "N_Features_Per_Occurrence": len(selected_features),
            "Test_Accuracy": test_accuracy,
            "Test_ROC_AUC": test_auc,
        })

        print(
            f"{condition:30s} | features={len(selected_features):2d} "
            f"| Test Accuracy={test_accuracy:.3f} | Test ROC-AUC={test_auc:.3f}"
        )

results = pd.DataFrame(all_results)

# Add absolute changes relative to each model's full-feature result.
results["Delta_Test_Accuracy"] = np.nan
results["Delta_Test_ROC_AUC"] = np.nan
for model_type in results["Model"].unique():
    full = results[(results["Model"] == model_type) & (results["Condition"] == "Full model")].iloc[0]
    mask = results["Model"] == model_type
    results.loc[mask, "Delta_Test_Accuracy"] = (
        results.loc[mask, "Test_Accuracy"] - full["Test_Accuracy"]
    )
    results.loc[mask, "Delta_Test_ROC_AUC"] = (
        results.loc[mask, "Test_ROC_AUC"] - full["Test_ROC_AUC"]
    )

out_csv = os.path.join(OUTPUT_DIR, "lstm_gru_ablation_summary.csv")
results.to_csv(out_csv, index=False)

# Also save a compact table suitable for copying into the paper.
compact = results[
    ["Model", "Condition", "Test_Accuracy", "Test_ROC_AUC",
     "Delta_Test_Accuracy", "Delta_Test_ROC_AUC"]
].copy()
compact.to_csv(os.path.join(OUTPUT_DIR, "lstm_gru_ablation_compact.csv"), index=False)

print("\nAblation study complete.")
print("Detailed results:", out_csv)
print("Compact results:", os.path.join(OUTPUT_DIR, "lstm_gru_ablation_compact.csv"))
print(results.to_string(index=False))
