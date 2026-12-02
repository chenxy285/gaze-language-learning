"""
Ablation study aligned with the full-model ML script.
Uses the saved participant split manifest, selected full-model configurations,
the same grouped CV, scaling, class-weight logic, and threshold procedure.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, f1_score

import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# 1. Settings and paths — match the full-model script
# =========================================================
BUFFER_S = 1.0
MODALITY = "ccf_feature_haar"

PROJECT_DIR = (
    THESIS_DIR + "/"
    "thesis_codes/outputs/model"
)

DATA_PATH = os.path.join(
    PROJECT_DIR, "data_prep", MODALITY,
    f"master_prediction_data_{BUFFER_S}.csv"
)
FULL_RESULTS_PATH = os.path.join(
    PROJECT_DIR, "results", MODALITY, "ml_full",
    f"buf{BUFFER_S}_tuning", "detailed_model_comparison_tuned.csv"
)
SPLIT_PATH = os.path.join(
    PROJECT_DIR, f"participant_split_buf{BUFFER_S}.csv"
)
SAVE_DIR = os.path.join(
    PROJECT_DIR, "results", MODALITY, "ablation", f"buf{BUFFER_S}_ablation_ml"
)
os.makedirs(SAVE_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
MODEL_NAMES = ["Random Forest", "XGBoost", "LightGBM"]

# =========================================================
# 2. Feature groups — match the full-model predictor set
# =========================================================
BASIC_GAZE = {
    "mean_fix_dur", "median_fix_dur", "max_fix_dur", "std_fix_dur",
    "mean_sac_amp", "median_sac_amp", "std_sac_amp", "Valid_Occurrences"
}
HAAR = {
    "Head_Hit_Rate", "Head_Dwell_Proportion",
    "Avg_Head_Fix_Duration", "Avg_Head_Fix_Dur", "Human_Hit_Rate"
}
CCF = {"Peak Rho", "Peak_Rho", "Latency", "Has_Synchrony"}
CONTEXT_EXACT = {"Session_order", "Difficulty_Code"}
CONTEXT_PREFIX = ("Story_", "Condition_")

# =========================================================
# 3. Hyperparameter candidates — same as full-model script
# =========================================================
CONFIGS = {
    "Random Forest": {
        "RF_default": dict(n_estimators=500, max_depth=None, min_samples_leaf=1, max_features="sqrt", class_weight="balanced"),
        "RF_depth3": dict(n_estimators=500, max_depth=3, min_samples_leaf=1, max_features="sqrt", class_weight="balanced"),
        "RF_depth5": dict(n_estimators=500, max_depth=5, min_samples_leaf=1, max_features="sqrt", class_weight="balanced"),
        "RF_depth7": dict(n_estimators=500, max_depth=7, min_samples_leaf=1, max_features="sqrt", class_weight="balanced"),
        "RF_leaf2": dict(n_estimators=500, max_depth=None, min_samples_leaf=2, max_features="sqrt", class_weight="balanced"),
        "RF_leaf4": dict(n_estimators=500, max_depth=None, min_samples_leaf=4, max_features="sqrt", class_weight="balanced"),
        "RF_leaf8": dict(n_estimators=500, max_depth=None, min_samples_leaf=8, max_features="sqrt", class_weight="balanced"),
    },
    "XGBoost": {
        "XGB_default": dict(n_estimators=100, learning_rate=0.05, max_depth=5, min_child_weight=1),
        "XGB_depth2": dict(n_estimators=100, learning_rate=0.05, max_depth=2, min_child_weight=1),
        "XGB_depth3": dict(n_estimators=100, learning_rate=0.05, max_depth=3, min_child_weight=1),
        "XGB_depth4": dict(n_estimators=100, learning_rate=0.05, max_depth=4, min_child_weight=1),
        "XGB_lr003": dict(n_estimators=100, learning_rate=0.03, max_depth=5, min_child_weight=1),
        "XGB_lr01": dict(n_estimators=100, learning_rate=0.10, max_depth=5, min_child_weight=1),
        "XGB_child3": dict(n_estimators=100, learning_rate=0.05, max_depth=5, min_child_weight=3),
        "XGB_child5": dict(n_estimators=100, learning_rate=0.05, max_depth=5, min_child_weight=5),
    },
    "LightGBM": {
        "LGBM_default": dict(n_estimators=100, learning_rate=0.05, num_leaves=31, max_depth=-1, min_child_samples=20),
        "LGBM_leaves7": dict(n_estimators=100, learning_rate=0.05, num_leaves=7, max_depth=-1, min_child_samples=20),
        "LGBM_leaves15": dict(n_estimators=100, learning_rate=0.05, num_leaves=15, max_depth=-1, min_child_samples=20),
        "LGBM_depth3": dict(n_estimators=100, learning_rate=0.05, num_leaves=31, max_depth=3, min_child_samples=20),
        "LGBM_child10": dict(n_estimators=100, learning_rate=0.05, num_leaves=31, max_depth=-1, min_child_samples=10),
        "LGBM_child5": dict(n_estimators=100, learning_rate=0.05, num_leaves=31, max_depth=-1, min_child_samples=5),
    },
}

def classify_features(columns):
    groups = {"Basic gaze": [], "HAAR": [], "CCF": [], "Contextual": []}
    unknown = []
    for col in columns:
        if col in BASIC_GAZE:
            groups["Basic gaze"].append(col)
        elif col in HAAR:
            groups["HAAR"].append(col)
        elif col in CCF:
            groups["CCF"].append(col)
        elif col in CONTEXT_EXACT or col.startswith(CONTEXT_PREFIX):
            groups["Contextual"].append(col)
        else:
            unknown.append(col)
    if unknown:
        raise ValueError(
            "Unassigned numeric predictors; classify them before running:\n"
            + "\n".join(unknown)
        )
    return groups

def read_selected_configs():
    if not os.path.exists(FULL_RESULTS_PATH):
        raise FileNotFoundError(f"Full-model results not found: {FULL_RESULTS_PATH}")
    results = pd.read_csv(FULL_RESULTS_PATH)
    selected = {}
    for model_name in MODEL_NAMES:
        rows = results.loc[results["Model"] == model_name]
        if rows.empty:
            raise ValueError(f"{model_name} missing from {FULL_RESULTS_PATH}")
        config_name = str(rows.iloc[0]["Best_Configuration"])
        if config_name not in CONFIGS[model_name]:
            raise ValueError(f"Unknown configuration {config_name!r} for {model_name}")
        selected[model_name] = (config_name, CONFIGS[model_name][config_name])
    return selected

def make_model(model_name, params, xgb_scale_pos_weight):
    if model_name == "Random Forest":
        return RandomForestClassifier(
            **params, random_state=RANDOM_STATE, n_jobs=-1
        )
    if model_name == "XGBoost":
        return xgb.XGBClassifier(
            **params, scale_pos_weight=xgb_scale_pos_weight,
            random_state=RANDOM_STATE, eval_metric="logloss"
        )
    if model_name == "LightGBM":
        return lgb.LGBMClassifier(
            **params, class_weight="balanced", importance_type="gain",
            random_state=RANDOM_STATE, verbosity=-1
        )
    raise ValueError(f"Unknown model: {model_name}")

def tune_threshold(y_true, probabilities):
    best_threshold, best_accuracy = 0.50, 0.0
    for threshold in np.arange(0.10, 0.91, 0.01):
        pred = (probabilities >= threshold).astype(int)
        accuracy = accuracy_score(y_true, pred)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = float(threshold)
    return best_threshold, float(best_accuracy)

def load_and_apply_manifest(df):
    if not os.path.exists(SPLIT_PATH):
        raise FileNotFoundError(
            f"Split manifest not found: {SPLIT_PATH}\n"
            "Run the full-model script first and use its saved manifest."
        )
    manifest = pd.read_csv(SPLIT_PATH, dtype={"Participant": str})
    if not {"Participant", "Split"}.issubset(manifest.columns):
        raise ValueError("Manifest must contain Participant and Split columns.")
    if manifest["Participant"].duplicated().any():
        raise ValueError("Duplicate participants in split manifest.")
    if not set(manifest["Split"].unique()).issubset({"train", "test"}):
        raise ValueError("Manifest Split values must be 'train' or 'test'.")

    df = df.copy()
    df["Participant"] = df["Participant"].astype(str)
    manifest["Participant"] = manifest["Participant"].astype(str)

    data_pids = set(df["Participant"].unique())
    manifest_pids = set(manifest["Participant"].unique())
    missing = manifest_pids - data_pids
    if missing:
        raise ValueError(f"Manifest participants missing from dataset: {sorted(missing)}")

    df = df[df["Participant"].isin(manifest_pids)].copy()
    split_map = manifest.set_index("Participant")["Split"]
    df["__split"] = df["Participant"].map(split_map)
    if df["__split"].isna().any():
        raise ValueError("Some rows could not be assigned to a split.")

    train_df = df[df["__split"] == "train"].copy()
    test_df = df[df["__split"] == "test"].copy()
    if set(train_df["Participant"]) & set(test_df["Participant"]):
        raise ValueError("Participant leakage detected.")
    return train_df, test_df

def evaluate_condition(
    model_name, params, condition, columns, X_train, X_test,
    y_train, y_test, groups_train, xgb_scale_pos_weight
):
    if not columns:
        raise ValueError(f"No features remain for {model_name}/{condition}")

    x_train, x_test = X_train[columns], X_test[columns]
    cv = StratifiedGroupKFold(n_splits=N_SPLITS)
    oof_prob = np.full(len(x_train), np.nan)
    fold_accuracies = []

    for fit_idx, val_idx in cv.split(x_train, y_train, groups=groups_train):
        scaler = StandardScaler()
        x_fit = pd.DataFrame(
            scaler.fit_transform(x_train.iloc[fit_idx]), columns=columns
        )
        x_val = pd.DataFrame(
            scaler.transform(x_train.iloc[val_idx]), columns=columns
        )
        model = make_model(model_name, params, xgb_scale_pos_weight)
        model.fit(x_fit, y_train.iloc[fit_idx])
        p = model.predict_proba(x_val)[:, 1]
        oof_prob[val_idx] = p
        fold_accuracies.append(
            accuracy_score(y_train.iloc[val_idx], (p >= 0.5).astype(int))
        )

    if np.isnan(oof_prob).any():
        raise RuntimeError(f"Missing OOF predictions for {model_name}/{condition}")

    threshold, oof_best_accuracy = tune_threshold(y_train.to_numpy(), oof_prob)

    scaler = StandardScaler()
    xtr_scaled = pd.DataFrame(scaler.fit_transform(x_train), columns=columns)
    xte_scaled = pd.DataFrame(scaler.transform(x_test), columns=columns)
    final_model = make_model(model_name, params, xgb_scale_pos_weight)
    final_model.fit(xtr_scaled, y_train)
    test_prob = final_model.predict_proba(xte_scaled)[:, 1]

    pred_05 = (test_prob >= 0.5).astype(int)
    pred_opt = (test_prob >= threshold).astype(int)

    # Primary metrics are calculated at the default threshold (0.5),
    # matching the predictive-performance table in the thesis.
    f1_low, f1_high = f1_score(
        y_test, pred_05, labels=[0, 1], average=None, zero_division=0
    )
    macro_f1 = f1_score(
        y_test, pred_05, labels=[0, 1], average="macro", zero_division=0
    )

    return {
        "Model": model_name,
        "Condition": condition,
        "Features_Remaining": len(columns),
        "Features_Removed": "; ".join(sorted(set(X_train.columns) - set(columns))),
        "Features_Used": "; ".join(columns),
        "CV_Accuracy_Mean": float(np.mean(fold_accuracies)),
        "CV_Accuracy_SD": float(np.std(fold_accuracies)),
        "Test_Accuracy": float(accuracy_score(y_test, pred_05)),
        "Test_ROC_AUC": float(roc_auc_score(y_test, test_prob)),
        "F1_Low": float(f1_low),
        "F1_High": float(f1_high),
        "Macro_F1": float(macro_f1),
        # Keep threshold-optimised results as supplementary diagnostics only.
        "OOF_Best_Accuracy": float(oof_best_accuracy),
        "OOF_Best_Threshold": float(threshold),
        "Test_Accuracy_Optimised_Threshold": float(accuracy_score(y_test, pred_opt)),
        "Test_Confusion_Matrix": str(confusion_matrix(y_test, pred_05, labels=[0, 1]).tolist()),
        "Test_Confusion_Matrix_Optimised": str(confusion_matrix(y_test, pred_opt, labels=[0, 1]).tolist()),
    }

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    if not {"Target", "Participant"}.issubset(df.columns):
        raise ValueError("Dataset must contain Target and Participant columns.")
    df["Participant"] = df["Participant"].astype(str)
    df["Target"] = df["Target"].astype(int)

    train_df, test_df = load_and_apply_manifest(df)

    X_train = (
        train_df.drop(columns=["Target", "Participant", "__split"])
        .select_dtypes(include=[np.number]).reset_index(drop=True)
    )
    X_test = (
        test_df.drop(columns=["Target", "Participant", "__split"])
        .select_dtypes(include=[np.number]).reset_index(drop=True)
    )
    y_train = train_df["Target"].reset_index(drop=True)
    y_test = test_df["Target"].reset_index(drop=True)
    groups_train = train_df["Participant"].reset_index(drop=True)

    if X_train.columns.tolist() != X_test.columns.tolist():
        raise ValueError("Train/test feature columns differ.")

    feature_groups = classify_features(X_train.columns.tolist())
    print("\nFeature groups:")
    for name, cols in feature_groups.items():
        print(f"  {name} ({len(cols)}): {cols}")

    print("\nShared participant split from full-model manifest:")
    print(f"  Train participants: {groups_train.nunique()}")
    print(f"  Test participants: {test_df['Participant'].nunique()}")
    print(f"  Train samples: {len(X_train)}; test samples: {len(X_test)}")
    print(f"  Train labels: Low={(y_train == 0).sum()}, High={(y_train == 1).sum()}")
    print(f"  Test labels: Low={(y_test == 0).sum()}, High={(y_test == 1).sum()}")

    selected_configs = read_selected_configs()
    print("\nSelected configurations from full-model results:")
    for name, (config_name, params) in selected_configs.items():
        print(f"  {name}: {config_name} {params}")

    # Same as full-model script: calculate once from the full outer training set.
    n_low, n_high = int((y_train == 0).sum()), int((y_train == 1).sum())
    xgb_scale_pos_weight = n_low / n_high if n_high else 1.0
    print(f"\nXGBoost scale_pos_weight={xgb_scale_pos_weight:.4f}")

    all_cols = X_train.columns.tolist()
    conditions = {
        "Full model": all_cols,
        "No Basic gaze": [c for c in all_cols if c not in feature_groups["Basic gaze"]],
        "No HAAR": [c for c in all_cols if c not in feature_groups["HAAR"]],
        "No CCF": [c for c in all_cols if c not in feature_groups["CCF"]],
        "No Contextual": [c for c in all_cols if c not in feature_groups["Contextual"]],
    }

    records = []
    for model_name, (config_name, params) in selected_configs.items():
        print(f"\n{'=' * 70}\n{model_name} — {config_name}\n{'=' * 70}")
        model_records = []
        for condition, cols in conditions.items():
            removed = sorted(set(all_cols) - set(cols))
            print(f"\n{condition}; removed: {removed}")
            result = evaluate_condition(
                model_name, params, condition, cols, X_train, X_test,
                y_train, y_test, groups_train, xgb_scale_pos_weight
            )
            result["Selected_Configuration"] = config_name
            model_records.append(result)
            print(
                f"CV Acc={result['CV_Accuracy_Mean']:.3f}; "
                f"Test AUC={result['Test_ROC_AUC']:.3f}; "
                f"Test Acc={result['Test_Accuracy']:.3f}; "
                f"F1 Low={result['F1_Low']:.3f}; "
                f"F1 High={result['F1_High']:.3f}; "
                f"Macro-F1={result['Macro_F1']:.3f}; "
                f"Test Acc@OOF threshold={result['Test_Accuracy_Optimised_Threshold']:.3f}"
            )

        model_df = pd.DataFrame(model_records)
        full_row = model_df.loc[model_df["Condition"] == "Full model"].iloc[0]
        for metric in [
            "CV_Accuracy_Mean", "Test_Accuracy", "Test_ROC_AUC",
            "F1_Low", "F1_High", "Macro_F1"
        ]:
            model_df[f"Delta_{metric}_vs_Full"] = model_df[metric] - full_row[metric]
        records.extend(model_df.to_dict("records"))

    results = pd.DataFrame(records)
    detailed_path = os.path.join(SAVE_DIR, "ablation_all_models_detailed.csv")
    results.to_csv(detailed_path, index=False)

    summary_columns = [
        "Model", "Selected_Configuration", "Condition", "Features_Remaining",
        "CV_Accuracy_Mean", "CV_Accuracy_SD", "Test_Accuracy",
        "Test_ROC_AUC", "F1_Low", "F1_High", "Macro_F1",
        "Delta_Test_Accuracy_vs_Full", "Delta_Test_ROC_AUC_vs_Full",
        "Delta_F1_Low_vs_Full", "Delta_F1_High_vs_Full",
        "Delta_Macro_F1_vs_Full"
    ]
    summary = results[summary_columns]
    summary_path = os.path.join(SAVE_DIR, "ablation_all_models_summary.csv")
    summary.to_csv(summary_path, index=False)

    plt.figure(figsize=(13, 7))
    sns.barplot(data=summary, x="Condition", y="Test_ROC_AUC", hue="Model")
    plt.ylim(0, 1.05)
    plt.ylabel("Held-out test ROC-AUC")
    plt.xlabel("")
    plt.title("Group-based ablation: Test AUC by model")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "ablation_test_auc_comparison.png"),
        dpi=300, bbox_inches="tight"
    )
    plt.close()

    delta = summary.loc[summary["Condition"] != "Full model"]
    plt.figure(figsize=(13, 7))
    sns.barplot(
        data=delta, x="Condition", y="Delta_Test_ROC_AUC_vs_Full", hue="Model"
    )
    plt.axhline(0, linewidth=1, color="black")
    plt.ylabel("Test ROC-AUC change relative to full model")
    plt.xlabel("")
    plt.title("Ablation effect on Test ROC-AUC (negative = decrease)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "ablation_delta_auc_comparison.png"),
        dpi=300, bbox_inches="tight"
    )
    plt.close()

    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nDetailed results: {detailed_path}")
    print(f"Summary: {summary_path}")
    print(f"Plots: {SAVE_DIR}")

if __name__ == "__main__":
    main()
