import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

import xgboost as xgb
import lightgbm as lgb

import warnings
warnings.filterwarnings("ignore", category=UserWarning)


# ==========================================
# 1. Load Data & Environment Setup
# ==========================================

BUFFER_S = 1.0

MODALITY = "ccf_feature_haar"

# 可选：
# "haar"
# "feature"
# "ccf"
# "feature_haar"
# "ccf_feature"
# "ccf_haar"
# "ccf_feature_haar"


feature_name_map = {

    # --------------------------
    # Basic gaze features
    # --------------------------
    "mean_fix_dur": "Mean fixation duration",
    "median_fix_dur": "Median fixation duration",
    "max_fix_dur": "Maximum fixation duration",
    "std_fix_dur": "Std. of fixation duration",

    "mean_sac_amp": "Mean saccade amplitude",
    "median_sac_amp": "Median saccade amplitude",
    "std_sac_amp": "Std. of saccade amplitude",

    "Valid_Occurrences": "Number of valid occurrences",

    # --------------------------
    # AOI allocation
    # --------------------------
    "Head_Hit_Rate": "Head hit rate",
    "Head_Dwell_Proportion": "Head dwell proportion",
    "Avg_Head_Fix_Duration": "Avg. head fixation duration",
    "Avg_Head_Fix_Dur": "Avg. head fixation duration",
    "Human_Hit_Rate": "Human hit rate",

    # --------------------------
    # Gaze–gesture synchrony
    # --------------------------
    "Peak Rho": "Peak Rho",
    "Peak_Rho": "Peak Rho",
    "Latency": "Latency",
    "Has_Synchrony": "Has synchrony",

    # --------------------------
    # Covariates
    # --------------------------
    "Session_order": "Session order",
    "Difficulty_Code": "Word difficulty",
    "Condition_simpel": "Simple condition",
    "Condition_complex": "Complex condition",

    "Story_kasteel": "Story: Kasteel",
    "Story_piraat": "Story: Piraat",
    "Story_stad": "Story: Stad",
}


# ==========================================
# 2. Paths
# ==========================================

DATA_PATH = (
    THESIS_DIR + f"/"
    f"thesis_codes/outputs/model/data_prep/"
    f"{MODALITY}/"
    f"master_prediction_data_{BUFFER_S}.csv"
)

SAVE_DIR = (
    THESIS_DIR + f"/"
    f"thesis_codes/outputs/model/results/"
    f"{MODALITY}/ml_full/"
    f"buf{BUFFER_S}_tuning"
)

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)


# ==========================================
# 3. Plotting Style
# ==========================================

plt.style.use('seaborn-v0_8-muted')
sns.set_context("talk")


# ==========================================
# 4. Load Data
# ==========================================

df = pd.read_csv(DATA_PATH)

# Participant-level grouping
groups = df['Participant']

# Numerical predictors only
X = df.drop(
    columns=['Target', 'Participant']
).select_dtypes(include=[np.number])

y = df['Target']

features = X.columns.tolist()


print("\n--- Modeling Preparation (Participant-level Split) ---")
print(f"Total Samples: {len(df)}")
print(f"Total Participants: {groups.nunique()}")
print(f"Feature List: {features}")
print(
    f"Label Distribution: "
    f"High(1)={sum(y == 1)}, "
    f"Low(0)={sum(y == 0)}\n"
)


# ==========================================
# 5. SHARED PARTICIPANT TRAIN / TEST SPLIT
# ==========================================
# Build the split once from participants present in BOTH datasets.
# Run this ML script first; the LSTM script reuses the saved manifest.

SPLIT_PATH = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/model/participant_split_buf"
    f"{BUFFER_S}.csv"
)

LSTM_DATA_PATH = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/model/data_prep_lstm/"
    f"{MODALITY}/master_lstm_full_info_{BUFFER_S}.csv"
)

# Normalize IDs to strings so that CSV dtype differences do not matter.
df["Participant"] = df["Participant"].astype(str)

df_lstm = pd.read_csv(LSTM_DATA_PATH)
df_lstm["Participant"] = df_lstm["Participant"].astype(str)

# Keep only participants with at least one complete [1, 2, 3] sequence in LSTM.
sequence_counts = (
    df_lstm.groupby(["File_base", "Word"])["Occurrence"].nunique()
)
complete_keys = sequence_counts[sequence_counts == 3].index
complete_lstm = (
    df_lstm.set_index(["File_base", "Word"])
    .loc[complete_keys]
    .reset_index()
)

ml_participants = set(df["Participant"].unique())
lstm_participants = set(complete_lstm["Participant"].unique())
common_participants = np.array(sorted(ml_participants & lstm_participants))

if len(common_participants) < 6:
    raise ValueError(
        "Too few participants are shared by ML and LSTM datasets: "
        f"{len(common_participants)}"
    )

# The split is made on unique participants, not on rows/sequences.
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_pid_idx, test_pid_idx = next(
    gss.split(
        np.zeros((len(common_participants), 1)),
        groups=common_participants
    )
)
train_participants = set(common_participants[train_pid_idx])
test_participants = set(common_participants[test_pid_idx])

manifest = pd.DataFrame({
    "Participant": list(train_participants) + list(test_participants),
    "Split": (["train"] * len(train_participants)) + (["test"] * len(test_participants))
})
manifest = manifest.sort_values("Participant").reset_index(drop=True)
os.makedirs(os.path.dirname(SPLIT_PATH), exist_ok=True)
manifest.to_csv(SPLIT_PATH, index=False)

# Save a concise audit of how many modeling samples each participant contributes.
ml_counts = df.groupby("Participant").size().rename("ML_samples")
lstm_counts = complete_lstm.groupby("Participant").size().rename("LSTM_occurrence_rows")
audit = pd.concat([ml_counts, lstm_counts], axis=1).fillna(0).astype(int).reset_index()
audit["Split"] = audit["Participant"].map(manifest.set_index("Participant")["Split"])
audit.to_csv(os.path.join(os.path.dirname(SPLIT_PATH), f"participant_sample_audit_buf{BUFFER_S}.csv"), index=False)
print(f"Saved shared participant split: {SPLIT_PATH}")
print("Shared participants:", len(common_participants))
print("Train participants:", len(train_participants))
print("Test participants:", len(test_participants))
print("Test IDs:", sorted(test_participants))

# Filter ML samples to the shared participant cohort, then apply the manifest.
df = df[df["Participant"].isin(common_participants)].reset_index(drop=True)
groups = df["Participant"]
X = df.drop(columns=["Target", "Participant"]).select_dtypes(include=[np.number])
y = df["Target"].reset_index(drop=True)
features = X.columns.tolist()

train_mask = df["Participant"].isin(train_participants).to_numpy()
test_mask = df["Participant"].isin(test_participants).to_numpy()

# Verify the shared manifest is fully represented in the ML data.
observed_ml_participants = set(df["Participant"].unique())
missing_ml = (train_participants | test_participants) - observed_ml_participants
if missing_ml:
    raise ValueError(f"Manifest participants missing from ML data: {sorted(missing_ml)}")
if train_participants & test_participants:
    raise ValueError("Participant leakage: train/test participant sets overlap.")
X_train = X.loc[train_mask].reset_index(drop=True)
X_test = X.loc[test_mask].reset_index(drop=True)
y_train = y.loc[train_mask].reset_index(drop=True)
y_test = y.loc[test_mask].reset_index(drop=True)
groups_train = groups.loc[train_mask].reset_index(drop=True)
groups_test = groups.loc[test_mask].reset_index(drop=True)

print("--- Shared Outer Train/Test Split ---")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Training participants: {groups_train.nunique()}")
print(f"Test participants: {groups_test.nunique()}")


# ==========================================
# 6. Class Ratio
# ==========================================
# IMPORTANT:
# Calculate class ratio using ONLY the training set.
# The held-out test set must not influence model training.

ratio = sum(y_train == 0) / sum(y_train == 1)

print(f"\nXGBoost scale_pos_weight: {ratio:.4f}")


# ==========================================
# 7. Hyperparameter Configurations
# ==========================================
#
# Stage 1:
# Compare configurations using ONLY
# 5-fold participant-level CV accuracy
# at the default threshold = 0.5.
#
# Stage 2:
# Select the best configuration for each model.
#
# Stage 3:
# Only after configuration selection,
# optimise the classification threshold.
#
# ==========================================


# --------------------------
# Random Forest
# --------------------------

rf_configs = {

    "RF_default": {
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced"
    },

    "RF_depth3": {
        "n_estimators": 500,
        "max_depth": 3,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced"
    },

    "RF_depth5": {
        "n_estimators": 500,
        "max_depth": 5,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced"
    },

    "RF_depth7": {
        "n_estimators": 500,
        "max_depth": 7,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced"
    },

    "RF_leaf2": {
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced"
    },

    "RF_leaf4": {
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "class_weight": "balanced"
    },

    "RF_leaf8": {
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 8,
        "max_features": "sqrt",
        "class_weight": "balanced"
    }
}


# --------------------------
# XGBoost
# --------------------------

xgb_configs = {

    "XGB_default": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 5,
        "min_child_weight": 1
    },

    "XGB_depth2": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 2,
        "min_child_weight": 1
    },

    "XGB_depth3": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_child_weight": 1
    },

    "XGB_depth4": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_child_weight": 1
    },

    "XGB_lr003": {
        "n_estimators": 100,
        "learning_rate": 0.03,
        "max_depth": 5,
        "min_child_weight": 1
    },

    "XGB_lr01": {
        "n_estimators": 100,
        "learning_rate": 0.10,
        "max_depth": 5,
        "min_child_weight": 1
    },

    "XGB_child3": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 5,
        "min_child_weight": 3
    },

    "XGB_child5": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 5,
        "min_child_weight": 5
    }
}


# --------------------------
# LightGBM
# --------------------------

lgb_configs = {

    "LGBM_default": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 20
    },

    "LGBM_leaves7": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "num_leaves": 7,
        "max_depth": -1,
        "min_child_samples": 20
    },

    "LGBM_leaves15": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": -1,
        "min_child_samples": 20
    },

    "LGBM_depth3": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 3,
        "min_child_samples": 20
    },

    "LGBM_child10": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 10
    },

    "LGBM_child5": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 5
    }
}


# ==========================================
# 8. Model Factory
# ==========================================

def create_model(model_name, params):

    if model_name == "Random Forest":

        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            class_weight=params["class_weight"],
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "XGBoost":

        return xgb.XGBClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            min_child_weight=params["min_child_weight"],
            scale_pos_weight=ratio,
            random_state=42,
            eval_metric="logloss"
        )

    elif model_name == "LightGBM":

        return lgb.LGBMClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            max_depth=params["max_depth"],
            min_child_samples=params["min_child_samples"],
            class_weight="balanced",
            importance_type="gain",
            random_state=42,
            verbosity=-1
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")


# ==========================================
# 9. Cross-Validation Function
# ==========================================
#
# This function evaluates ONE configuration.
#
# IMPORTANT:
# Only threshold = 0.5 is used here.
#
# This stage is ONLY for selecting
# the best hyperparameter configuration.
#
# ==========================================

def evaluate_configuration(
    model_name,
    params,
    X_train,
    y_train,
    groups_train
):

    cv = StratifiedGroupKFold(
        n_splits=5
    )

    cv_scores = []

    for fold, (
        c_train_idx,
        c_val_idx
    ) in enumerate(
        cv.split(
            X_train,
            y_train,
            groups=groups_train
        ),
        start=1
    ):

        # -------------------------------
        # Fold data
        # -------------------------------

        curr_X_train_raw = X_train.iloc[
            c_train_idx
        ]

        curr_y_train = y_train.iloc[
            c_train_idx
        ]

        curr_X_val_raw = X_train.iloc[
            c_val_idx
        ]

        curr_y_val = y_train.iloc[
            c_val_idx
        ]


        # -------------------------------
        # Scaling
        # -------------------------------

        fold_scaler = StandardScaler()

        curr_X_train_df = pd.DataFrame(
            fold_scaler.fit_transform(
                curr_X_train_raw
            ),
            columns=features
        )

        curr_X_val_df = pd.DataFrame(
            fold_scaler.transform(
                curr_X_val_raw
            ),
            columns=features
        )


        # -------------------------------
        # Create fresh model
        # -------------------------------

        model = create_model(
            model_name,
            params
        )


        # -------------------------------
        # Train
        # -------------------------------

        model.fit(
            curr_X_train_df,
            curr_y_train
        )


        # -------------------------------
        # Prediction
        # Default threshold = 0.5
        # -------------------------------

        fold_prob = model.predict_proba(
            curr_X_val_df
        )[:, 1]

        fold_pred = (
            fold_prob >= 0.5
        ).astype(int)


        fold_accuracy = accuracy_score(
            curr_y_val,
            fold_pred
        )

        cv_scores.append(
            fold_accuracy
        )


    return (
        np.mean(cv_scores),
        np.std(cv_scores)
    )


# ==========================================
# 10. Stage 1:
#     Hyperparameter Configuration Selection
# ==========================================

all_configurations = {

    "Random Forest": rf_configs,
    "XGBoost": xgb_configs,
    "LightGBM": lgb_configs
}


configuration_results = []

best_configurations = {}


for model_name, configs in all_configurations.items():

    print("\n==========================================")
    print(f"CONFIGURATION SEARCH: {model_name}")
    print("==========================================")

    model_results = []

    for config_name, params in configs.items():

        print(
            f"\nTesting configuration: "
            f"{config_name}"
        )

        mean_cv_acc, std_cv_acc = (
            evaluate_configuration(
                model_name,
                params,
                X_train,
                y_train,
                groups_train
            )
        )

        print(
            f"CV Accuracy @ 0.5 = "
            f"{mean_cv_acc:.4f} "
            f"(SD = {std_cv_acc:.4f})"
        )

        model_results.append({
            "Model": model_name,
            "Configuration": config_name,
            "CV_Accuracy_0.5": mean_cv_acc,
            "CV_SD": std_cv_acc
        })


    # --------------------------------------
    # Store all configurations
    # --------------------------------------

    configuration_results.extend(
        model_results
    )


    # --------------------------------------
    # Select best configuration
    # --------------------------------------

    best_result = max(
        model_results,
        key=lambda x: x["CV_Accuracy_0.5"]
    )

    best_configurations[
        model_name
    ] = best_result["Configuration"]

    print("\n>>> BEST CONFIGURATION")

    print(
        f"{model_name}: "
        f"{best_result['Configuration']}"
    )

    print(
        f"CV Accuracy @ 0.5: "
        f"{best_result['CV_Accuracy_0.5']:.4f}"
    )


# ==========================================
# 11. Save Configuration Search Results
# ==========================================

config_report_df = pd.DataFrame(
    configuration_results
)

config_report_df.to_csv(
    os.path.join(
        SAVE_DIR,
        "hyperparameter_ablation_results.csv"
    ),
    index=False
)


print("\n==========================================")
print("BEST CONFIGURATIONS")
print("==========================================")

for model_name, config_name in (
    best_configurations.items()
):

    print(
        f"{model_name}: "
        f"{config_name}"
    )


# ==========================================
# 12. Function:
#     Find Best Threshold
# ==========================================

def find_best_threshold(
    y_true,
    y_prob
):

    thresholds = np.arange(
        0.10,
        0.91,
        0.01
    )

    best_threshold = 0.50
    best_accuracy = 0.0

    for threshold in thresholds:

        y_pred = (
            y_prob >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_threshold = threshold


    return (
        best_threshold,
        best_accuracy
    )


# ==========================================
# 13. Stage 2:
#     Threshold Optimisation
# ==========================================
#
# IMPORTANT:
# Only the BEST configuration selected
# in Stage 1 is used here.
#
# OOF predictions are generated again.
#
# ==========================================

final_results = []
roc_plot_data = []


for model_name in all_configurations.keys():

    print("\n==========================================")
    print(
        f"FINAL EVALUATION: {model_name}"
    )
    print("==========================================")


    # --------------------------------------
    # Get selected configuration
    # --------------------------------------

    best_config_name = (
        best_configurations[
            model_name
        ]
    )

    best_params = (
        all_configurations[
            model_name
        ][
            best_config_name
        ]
    )


    print(
        f"Selected configuration: "
        f"{best_config_name}"
    )


    # --------------------------------------
    # Generate OOF probabilities
    # --------------------------------------

    cv = StratifiedGroupKFold(
        n_splits=5
    )

    cv_scores = []

    oof_prob = np.zeros(
        len(X_train)
    )


    for fold, (
        c_train_idx,
        c_val_idx
    ) in enumerate(
        cv.split(
            X_train,
            y_train,
            groups=groups_train
        ),
        start=1
    ):


        # -------------------------------
        # Fold data
        # -------------------------------

        curr_X_train_raw = X_train.iloc[
            c_train_idx
        ]

        curr_y_train = y_train.iloc[
            c_train_idx
        ]

        curr_X_val_raw = X_train.iloc[
            c_val_idx
        ]

        curr_y_val = y_train.iloc[
            c_val_idx
        ]


        # -------------------------------
        # Scaling
        # -------------------------------

        fold_scaler = StandardScaler()

        curr_X_train_df = pd.DataFrame(
            fold_scaler.fit_transform(
                curr_X_train_raw
            ),
            columns=features
        )

        curr_X_val_df = pd.DataFrame(
            fold_scaler.transform(
                curr_X_val_raw
            ),
            columns=features
        )


        # -------------------------------
        # Fresh model
        # -------------------------------

        model = create_model(
            model_name,
            best_params
        )


        # -------------------------------
        # Train
        # -------------------------------

        model.fit(
            curr_X_train_df,
            curr_y_train
        )


        # -------------------------------
        # OOF probability
        # -------------------------------

        fold_prob = model.predict_proba(
            curr_X_val_df
        )[:, 1]


        # Default threshold = 0.5

        fold_pred = (
            fold_prob >= 0.5
        ).astype(int)


        fold_accuracy = accuracy_score(
            curr_y_val,
            fold_pred
        )

        cv_scores.append(
            fold_accuracy
        )


        # Save OOF probability

        oof_prob[c_val_idx] = (
            fold_prob
        )


        print(
            f"Fold {fold}: "
            f"Accuracy = "
            f"{fold_accuracy:.4f}"
        )


    # --------------------------------------
    # Mean CV Accuracy
    # --------------------------------------

    mean_cv_acc = np.mean(
        cv_scores
    )

    std_cv_acc = np.std(
        cv_scores
    )


    # --------------------------------------
    # Best Threshold
    # --------------------------------------

    best_threshold, oof_best_acc = (
        find_best_threshold(
            y_train.to_numpy(),
            oof_prob
        )
    )


    print("\n--- Threshold Optimisation ---")

    print(
        f"Selected configuration: "
        f"{best_config_name}"
    )

    print(
        f"CV Accuracy @ 0.50: "
        f"{mean_cv_acc:.4f}"
    )

    print(
        f"CV SD @ 0.50: "
        f"{std_cv_acc:.4f}"
    )

    print(
        f"Best threshold: "
        f"{best_threshold:.2f}"
    )

    print(
        f"OOF Accuracy @ best threshold: "
        f"{oof_best_acc:.4f}"
    )


    # ======================================
    # Stage 3:
    # Final Model
    # ======================================

    final_scaler = StandardScaler()


    X_train_full_df = pd.DataFrame(
        final_scaler.fit_transform(
            X_train
        ),
        columns=features
    )


    X_test_full_df = pd.DataFrame(
        final_scaler.transform(
            X_test
        ),
        columns=features
    )


    # --------------------------------------
    # Create final model
    # --------------------------------------

    final_model = create_model(
        model_name,
        best_params
    )


    # --------------------------------------
    # Train on ALL 80% training data
    # --------------------------------------

    final_model.fit(
        X_train_full_df,
        y_train
    )


    # ======================================
    # Test Probability
    # ======================================

    y_prob = final_model.predict_proba(
        X_test_full_df
    )[:, 1]


    # ======================================
    # Test Accuracy @ 0.5
    # ======================================

    y_pred_default = (
        y_prob >= 0.5
    ).astype(int)


    default_acc = accuracy_score(
        y_test,
        y_pred_default
    )


    # ======================================
    # Test Accuracy @ Best Threshold
    # ======================================

    y_pred_best = (
        y_prob >= best_threshold
    ).astype(int)


    best_acc = accuracy_score(
        y_test,
        y_pred_best
    )

    ##### test

    print(f"\n[{model_name}] Threshold comparison")
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Test accuracy @ 0.5: {default_acc:.4f}")
    print(f"Test accuracy @ best threshold: {best_acc:.4f}")

    print(
        "Number of different predictions:",
        np.sum(y_pred_default != y_pred_best)
    )

    print("\nConfusion matrix @ 0.5:")
    print(confusion_matrix(y_test, y_pred_default, labels=[0, 1]))

    print("\nConfusion matrix @ best threshold:")
    print(confusion_matrix(y_test, y_pred_best, labels=[0, 1]))



    # ======================================
    # Confusion Matrix
    # ======================================

    cm = confusion_matrix(
        y_test,
        y_pred_default,
        labels=[0, 1]
    )


    plt.figure(
        figsize=(5, 4)
    )


    ax = sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Low', 'High'],
        yticklabels=['Low', 'High'],
        annot_kws={"size": 26, "weight": "bold"},
        cbar_kws={"ticks": [0, 5, 10, 15, 20]}
    )

    # Colorbar tick label font size
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=16)


    plt.xlabel('Predicted',fontsize=16)
    plt.ylabel('Actual',fontsize=16)

    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)



    # plt.title(
    #     f'Confusion Matrix - {model_name}\n'
    #     f'{best_config_name}\n'
    #     f'Threshold = {best_threshold:.2f}'
    # )


    plt.tight_layout()


    plt.savefig(
        os.path.join(
            SAVE_DIR,
            f"confusion_matrix_"
            f"{model_name.replace(' ', '_')}.png"
        ),
        dpi=300,
        bbox_inches='tight'
    )


    plt.close()


    # ======================================
    # ROC-AUC
    # ======================================

    fpr, tpr, _ = roc_curve(
        y_test,
        y_prob
    )


    test_auc = roc_auc_score(
        y_test,
        y_prob
    )


    # ======================================
    # Print Final Results
    # ======================================

    print("\n--- Final Test Results ---")

    print(
        f"[{model_name}]"
    )

    print(
        f"   Configuration: "
        f"{best_config_name}"
    )

    print(
        f"   CV Accuracy @ 0.50: "
        f"{mean_cv_acc:.4f}"
    )

    print(
        f"   Best Threshold: "
        f"{best_threshold:.2f}"
    )

    print(
        f"   OOF Accuracy @ Best Threshold: "
        f"{oof_best_acc:.4f}"
    )

    print(
        f"   Test Accuracy @ 0.50: "
        f"{default_acc:.4f}"
    )

    print(
        f"   Test Accuracy @ Best Threshold: "
        f"{best_acc:.4f}"
    )

    print(
        f"   ROC-AUC: "
        f"{test_auc:.4f}"
    )


    # ======================================
    # Save Results
    # ======================================

    final_results.append({

        "Model":
            model_name,

        "Best_Configuration":
            best_config_name,

        "CV_Accuracy_0.5":
            mean_cv_acc,

        "CV_SD":
            std_cv_acc,

        "OOF_Best_Accuracy":
            oof_best_acc,

        "Best_Threshold":
            best_threshold,

        "Test_Accuracy_0.5":
            default_acc,

        "Test_Accuracy_Best_Threshold":
            best_acc,

        "AUC":
            test_auc
    })


    # ======================================
    # Store ROC data
    # ======================================

    roc_plot_data.append({

        "name":
            model_name,

        "configuration":
            best_config_name,

        "fpr":
            fpr,

        "tpr":
            tpr,

        "auc":
            test_auc
    })


    # ======================================
    # Feature Importance
    # ======================================

    if hasattr(
        final_model,
        "feature_importances_"
    ):

        fi_df = pd.DataFrame({
            "Feature": features,
            "Importance": final_model.feature_importances_
        })

        # Normalize importance scores to sum to 1
        total_importance = fi_df["Importance"].sum()

        if total_importance > 0:
            fi_df["Importance"] = (
                    fi_df["Importance"] / total_importance
            )

        fi_df = fi_df.sort_values(
            by="Importance",
            ascending=False
        )


        fi_df["Feature"] = (
            fi_df["Feature"]
            .replace(feature_name_map)
        )


        # -------------------------------
        # Save CSV
        # -------------------------------

        fi_df.to_csv(
            os.path.join(
                SAVE_DIR,
                f"feature_importance_"
                f"{model_name.replace(' ', '_')}.csv"
            ),
            index=False
        )



        # -------------------------------
        # Plot: narrow portrait layout
        # -------------------------------

        fig_height = max(5, len(fi_df) * 0.42)

        fig, ax = plt.subplots(
            figsize=(4.8, fig_height)
        )

        sns.barplot(
            data=fi_df,
            x="Importance",
            y="Feature",
            palette="viridis",
            ax=ax
        )

        ax.set_xlabel(
            "Importance Score",
            fontsize=15,
            labelpad=6
        )

        from matplotlib.ticker import MaxNLocator, StrMethodFormatter

        # Show more x-axis ticks
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

        # Keep the rightmost tick and label visible
        ax.margins(x=0.05)

        ax.set_ylabel("")

        ax.tick_params(axis="y", labelsize=15, pad=3)
        ax.tick_params(axis="x", labelsize=12)

        # Explicitly control the plotting area
        fig.subplots_adjust(
            left=0.48,
            right=0.97,
            top=0.98,
            bottom=0.12
        )

        fig.savefig(
            os.path.join(
                SAVE_DIR,
                f"feature_importance_plot_"
                f"{model_name.replace(' ', '_')}.png"
            ),
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.08
        )

        plt.close(fig)


# ==========================================
# 14. Final Model Comparison
# ==========================================

report_df = pd.DataFrame(
    final_results
)


report_df.to_csv(
    os.path.join(
        SAVE_DIR,
        "detailed_model_comparison_tuned.csv"
    ),
    index=False
)


print(
    "\n=========================================="
)

print(
    "--- FINAL MODEL COMPARISON REPORT ---"
)

print(
    "==========================================\n"
)


print(
    report_df.to_string(
        index=False
    )
)


# ==========================================
# 15. ROC Curves
# ==========================================

plt.figure(
    figsize=(10, 8)
)


colors = [
    "#E67E22",
    "#27AE60",
    "#2980B9"
]


for i, data in enumerate(
    roc_plot_data
):

    plt.plot(
        data["fpr"],
        data["tpr"],
        color=colors[i],
        lw=3,
        label=(
            f'{data["name"]} '
            f'(AUC = {data["auc"]:.2f})'
        )
    )


plt.plot(
    [0, 1],
    [0, 1],
    color="grey",
    lw=1,
    linestyle="--"
)


plt.xlabel(
    "False Positive Rate (1 - Specificity)"
)

plt.ylabel(
    "True Positive Rate (Sensitivity)"
)


plt.title(
    "Multi-Model ROC Analysis"
)


plt.legend(
    loc="lower right"
)


plt.grid(
    alpha=0.2
)


plt.savefig(
    os.path.join(
        SAVE_DIR,
        "combined_roc_plot_tuned.png"
    ),
    dpi=300
)


plt.show()


# ==========================================
# 16. Accuracy Comparison
# ==========================================

plt.figure(
    figsize=(13, 6)
)


plot_acc_df = report_df.melt(
    id_vars="Model",

    value_vars=[
        "CV_Accuracy_0.5",
        "Test_Accuracy_0.5",
        "Test_Accuracy_Best_Threshold"
    ],

    var_name="Metric",

    value_name="Accuracy"
)


plot_acc_df["Metric"] = (
    plot_acc_df["Metric"]
    .replace({

        "CV_Accuracy_0.5":
            "Cross-validation @ 0.5",

        "Test_Accuracy_0.5":
            "Held-out test @ 0.5",

        "Test_Accuracy_Best_Threshold":
            "Held-out test @ best threshold"
    })
)


ax = sns.barplot(
    x="Model",
    y="Accuracy",
    hue="Metric",
    data=plot_acc_df,
    palette="muted"
)


# Display values above bars

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=12,
        fontweight="bold"
    )


plt.title(
    "Tuned Model Accuracy Comparison"
)


plt.ylim(
    0,
    1.1
)


plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        SAVE_DIR,
        "tuned_accuracy_comparison.png"
    ),
    dpi=300
)


plt.show()

