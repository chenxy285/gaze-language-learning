"""Ablation study for RF, XGBoost, and LightGBM.
Reads each model's best full-feature configuration from the original results CSV.
Matches original model_build.py split, CV, and XGBoost class-weight logic.
Uses the same participant-level outer split for all 15 model/feature conditions.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore", category=UserWarning)

# ---- Edit these paths/settings if needed ----
BUFFER_S = 1.0
MODALITY = "ccf_feature_haar"
BASE_DIR = OUTPUTS_DIR + "/model"
DATA_PATH = os.path.join(BASE_DIR, "data_prep", MODALITY, f"master_prediction_data_{BUFFER_S}.csv")
RESULTS_PATH = os.path.join(BASE_DIR, "results", MODALITY, f"buf{BUFFER_S}_tuning", "detailed_model_comparison_tuned.csv")
SAVE_DIR = os.path.join(BASE_DIR, "results", MODALITY, f"buf{BUFFER_S}_ablation_ml")
os.makedirs(SAVE_DIR, exist_ok=True)

RANDOM_STATE, TEST_SIZE, N_SPLITS = 42, 0.20, 5
MODEL_NAMES = ["Random Forest", "XGBoost", "LightGBM"]

# Feature groups: update these sets if the actual CSV uses different names.
BASIC_GAZE = {"mean_fix_dur", "median_fix_dur", "max_fix_dur", "std_fix_dur",
              "mean_sac_amp", "median_sac_amp", "std_sac_amp", "Valid_Occurrences"}
HAAR = {"Head_Hit_Rate", "Head_Dwell_Proportion", "Avg_Head_Fix_Duration",
        "Avg_Head_Fix_Dur", "Human_Hit_Rate"}
CCF = {"Peak Rho", "Peak_Rho", "Latency", "Has_Synchrony"}
CONTEXT_EXACT = {"Session_order", "Difficulty_Code"}
CONTEXT_PREFIX = ("Story_", "Condition_")

CONFIGS = {
 "Random Forest": {
  "RF_default": dict(n_estimators=500,max_depth=None,min_samples_leaf=1,max_features="sqrt",class_weight="balanced"),
  "RF_depth3": dict(n_estimators=500,max_depth=3,min_samples_leaf=1,max_features="sqrt",class_weight="balanced"),
  "RF_depth5": dict(n_estimators=500,max_depth=5,min_samples_leaf=1,max_features="sqrt",class_weight="balanced"),
  "RF_depth7": dict(n_estimators=500,max_depth=7,min_samples_leaf=1,max_features="sqrt",class_weight="balanced"),
  "RF_leaf2": dict(n_estimators=500,max_depth=None,min_samples_leaf=2,max_features="sqrt",class_weight="balanced"),
  "RF_leaf4": dict(n_estimators=500,max_depth=None,min_samples_leaf=4,max_features="sqrt",class_weight="balanced"),
  "RF_leaf8": dict(n_estimators=500,max_depth=None,min_samples_leaf=8,max_features="sqrt",class_weight="balanced"),
 },
 "XGBoost": {
  "XGB_default": dict(n_estimators=100,learning_rate=.05,max_depth=5,min_child_weight=1),
  "XGB_depth2": dict(n_estimators=100,learning_rate=.05,max_depth=2,min_child_weight=1),
  "XGB_depth3": dict(n_estimators=100,learning_rate=.05,max_depth=3,min_child_weight=1),
  "XGB_depth4": dict(n_estimators=100,learning_rate=.05,max_depth=4,min_child_weight=1),
  "XGB_lr003": dict(n_estimators=100,learning_rate=.03,max_depth=5,min_child_weight=1),
  "XGB_lr01": dict(n_estimators=100,learning_rate=.10,max_depth=5,min_child_weight=1),
  "XGB_child3": dict(n_estimators=100,learning_rate=.05,max_depth=5,min_child_weight=3),
  "XGB_child5": dict(n_estimators=100,learning_rate=.05,max_depth=5,min_child_weight=5),
 },
 "LightGBM": {
  "LGBM_default": dict(n_estimators=100,learning_rate=.05,num_leaves=31,max_depth=-1,min_child_samples=20),
  "LGBM_leaves7": dict(n_estimators=100,learning_rate=.05,num_leaves=7,max_depth=-1,min_child_samples=20),
  "LGBM_leaves15": dict(n_estimators=100,learning_rate=.05,num_leaves=15,max_depth=-1,min_child_samples=20),
  "LGBM_depth3": dict(n_estimators=100,learning_rate=.05,num_leaves=31,max_depth=3,min_child_samples=20),
  "LGBM_child10": dict(n_estimators=100,learning_rate=.05,num_leaves=31,max_depth=-1,min_child_samples=10),
  "LGBM_child5": dict(n_estimators=100,learning_rate=.05,num_leaves=31,max_depth=-1,min_child_samples=5),
 }
}

def classify_features(cols):
    groups = {"Basic gaze": [], "HAAR": [], "CCF": [], "Contextual": []}
    unknown = []
    for c in cols:
        if c in BASIC_GAZE: groups["Basic gaze"].append(c)
        elif c in HAAR: groups["HAAR"].append(c)
        elif c in CCF: groups["CCF"].append(c)
        elif c in CONTEXT_EXACT or c.startswith(CONTEXT_PREFIX): groups["Contextual"].append(c)
        else: unknown.append(c)
    if unknown:
        raise ValueError("Unassigned numeric predictors; classify before running:\n" + "\n".join(unknown))
    return groups

def read_configs():
    res = pd.read_csv(RESULTS_PATH)
    chosen = {}
    for name in MODEL_NAMES:
        rows = res.loc[res["Model"] == name]
        if rows.empty: raise ValueError(f"{name} missing from {RESULTS_PATH}")
        config = str(rows.iloc[0]["Best_Configuration"])
        if config not in CONFIGS[name]: raise ValueError(f"Unknown config {config} for {name}")
        chosen[name] = (config, CONFIGS[name][config])
    return chosen

def make_model(name, params, xgb_scale_pos_weight):
    """Use the same model parameters as the original model_build.py."""
    if name == "Random Forest":
        return RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
    if name == "XGBoost":
        # Match original logic: one ratio calculated from the complete outer
        # training set and reused in every CV fold and the final fit.
        return xgb.XGBClassifier(
            **params,
            scale_pos_weight=xgb_scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="logloss"
        )
    return lgb.LGBMClassifier(
        **params,
        class_weight="balanced",
        importance_type="gain",
        random_state=RANDOM_STATE,
        verbosity=-1
    )

def tune_threshold(y, p):
    best_t, best_acc = .5, -1
    for t in np.arange(.10, .91, .01):
        acc = accuracy_score(y, (p >= t).astype(int))
        if acc > best_acc: best_t, best_acc = float(t), float(acc)
    return best_t, best_acc

def evaluate(name, params, condition, cols, Xtr, Xte, ytr, yte, gtr, xgb_scale_pos_weight):
    if not cols: raise ValueError(f"No features remain for {name}/{condition}")
    a, b = Xtr[cols], Xte[cols]
    cv = StratifiedGroupKFold(n_splits=N_SPLITS)  # Match original: shuffle=False
    oof = np.full(len(a), np.nan)
    fold_acc, fold_auc = [], []
    for fit_i, val_i in cv.split(a, ytr, groups=gtr):
        scaler = StandardScaler()
        xf = pd.DataFrame(scaler.fit_transform(a.iloc[fit_i]), columns=cols)
        xv = pd.DataFrame(scaler.transform(a.iloc[val_i]), columns=cols)
        model = make_model(name, params, xgb_scale_pos_weight)
        model.fit(xf, ytr.iloc[fit_i])
        p = model.predict_proba(xv)[:, 1]
        oof[val_i] = p
        fold_acc.append(accuracy_score(ytr.iloc[val_i], (p >= .5).astype(int)))
        if ytr.iloc[val_i].nunique() == 2:
            fold_auc.append(roc_auc_score(ytr.iloc[val_i], p))
    if np.isnan(oof).any(): raise RuntimeError(f"Missing OOF predictions for {name}/{condition}")
    oof_auc = roc_auc_score(ytr, oof) if ytr.nunique() == 2 else np.nan
    threshold, oof_acc = tune_threshold(ytr.to_numpy(), oof)

    scaler = StandardScaler()
    xtr_s = pd.DataFrame(scaler.fit_transform(a), columns=cols)
    xte_s = pd.DataFrame(scaler.transform(b), columns=cols)
    final = make_model(name, params, xgb_scale_pos_weight)
    final.fit(xtr_s, ytr)
    prob = final.predict_proba(xte_s)[:, 1]
    p05, popt = (prob >= .5).astype(int), (prob >= threshold).astype(int)
    return {
        "Model": name, "Condition": condition, "Features_Remaining": len(cols),
        "Features_Removed": "; ".join(sorted(set(Xtr.columns)-set(cols))),
        "Features_Used": "; ".join(cols),
        "CV_Accuracy_0.5_Mean": float(np.mean(fold_acc)),
        "CV_Accuracy_0.5_SD": float(np.std(fold_acc)),
        "CV_AUC_OOF": float(oof_auc),
        "Mean_Fold_AUC": float(np.mean(fold_auc)) if fold_auc else np.nan,
        "OOF_Best_Accuracy": float(oof_acc), "OOF_Best_Threshold": float(threshold),
        "Test_Accuracy_0.5": float(accuracy_score(yte, p05)),
        "Test_Accuracy_Optimised_Threshold": float(accuracy_score(yte, popt)),
        "Test_AUC": float(roc_auc_score(yte, prob)) if yte.nunique() == 2 else np.nan,
        "Test_Confusion_Matrix_Optimised": str(confusion_matrix(yte, popt, labels=[0,1]).tolist())
    }

def main():
    if not os.path.exists(DATA_PATH): raise FileNotFoundError(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    if "Target" not in df or "Participant" not in df:
        raise ValueError("CSV must contain Target and Participant columns.")
    groups, y = df["Participant"], df["Target"].astype(int)
    X = df.drop(columns=["Target", "Participant"]).select_dtypes(include=[np.number])
    fg = classify_features(X.columns.tolist())
    print("Feature groups:")
    for k, v in fg.items(): print(f"  {k} ({len(v)}): {v}")

    chosen = read_configs()
    print("\nCV protocol: StratifiedGroupKFold(n_splits=5), shuffle=False (matching original model_build.py)")
    print("\nSelected full-feature configurations:")
    for n, (cn, p) in chosen.items(): print(f"  {n}: {cn} {p}")

    # Shared participant-level split for all 15 conditions.
    split = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    tr_i, te_i = next(split.split(X, y, groups=groups))
    Xtr, Xte = X.iloc[tr_i].copy(), X.iloc[te_i].copy()
    ytr, yte = y.iloc[tr_i].copy(), y.iloc[te_i].copy()
    gtr = groups.iloc[tr_i].copy()

    # Match original model_build.py: compute XGBoost class ratio once from
    # the complete outer training set, not separately inside each CV fold.
    n_pos = int((ytr == 1).sum())
    n_neg = int((ytr == 0).sum())
    xgb_scale_pos_weight = n_neg / n_pos if n_pos else 1.0
    print(f"\nXGBoost scale_pos_weight (outer training set)={xgb_scale_pos_weight:.4f}")
    print(f"Train participants={groups.iloc[tr_i].nunique()}, test participants={groups.iloc[te_i].nunique()}")

    all_cols = X.columns.tolist()
    conditions = {
        "Full model": all_cols,
        "No Basic gaze": [c for c in all_cols if c not in fg["Basic gaze"]],
        "No HAAR": [c for c in all_cols if c not in fg["HAAR"]],
        "No CCF": [c for c in all_cols if c not in fg["CCF"]],
        "No Contextual": [c for c in all_cols if c not in fg["Contextual"]],
    }
    records = []
    for model_name, (config_name, params) in chosen.items():
        print(f"\n{'='*70}\n{model_name} — configuration: {config_name}")
        model_records = []
        for condition, cols in conditions.items():
            print(f"\n{condition}; removed: {sorted(set(all_cols)-set(cols))}")
            r = evaluate(model_name, params, condition, cols, Xtr, Xte, ytr, yte, gtr, xgb_scale_pos_weight)
            r["Selected_Configuration"] = config_name
            model_records.append(r)
            print(f"CV AUC={r['CV_AUC_OOF']:.3f}; Test AUC={r['Test_AUC']:.3f}; "
                  f"Test Acc@0.5={r['Test_Accuracy_0.5']:.3f}; "
                  f"Test Acc@OOF threshold={r['Test_Accuracy_Optimised_Threshold']:.3f}")
        mdf = pd.DataFrame(model_records)
        full = mdf.loc[mdf["Condition"] == "Full model"].iloc[0]
        for metric in ["CV_AUC_OOF", "Test_AUC", "Test_Accuracy_0.5",
                       "Test_Accuracy_Optimised_Threshold"]:
            mdf[f"Delta_{metric}_vs_Full"] = mdf[metric] - full[metric]
        records.extend(mdf.to_dict("records"))

    result = pd.DataFrame(records)
    result.to_csv(os.path.join(SAVE_DIR, "ablation_all_models_detailed.csv"), index=False)
    summary_cols = ["Model", "Selected_Configuration", "Condition", "Features_Remaining",
                    "CV_AUC_OOF", "CV_Accuracy_0.5_Mean", "CV_Accuracy_0.5_SD",
                    "Test_AUC", "Test_Accuracy_0.5",
                    "Test_Accuracy_Optimised_Threshold",
                    "Delta_Test_AUC_vs_Full", "Delta_Test_Accuracy_0.5_vs_Full"]
    summary = result[summary_cols]
    summary.to_csv(os.path.join(SAVE_DIR, "ablation_all_models_summary.csv"), index=False)

    plt.figure(figsize=(13, 7))
    sns.barplot(data=summary, x="Condition", y="Test_AUC", hue="Model")
    plt.ylim(0, 1.05); plt.ylabel("Held-out test AUC"); plt.xlabel("")
    plt.title("Group-based ablation: Test AUC by model")
    plt.xticks(rotation=15, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "ablation_test_auc_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    delta = summary.loc[summary["Condition"] != "Full model"]
    plt.figure(figsize=(13, 7))
    sns.barplot(data=delta, x="Condition", y="Delta_Test_AUC_vs_Full", hue="Model")
    plt.axhline(0, linewidth=1, color="black")
    plt.ylabel("Test AUC change relative to full model"); plt.xlabel("")
    plt.title("Ablation effect on Test AUC (negative = decrease)")
    plt.xticks(rotation=15, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "ablation_delta_auc_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nOutputs saved to: {SAVE_DIR}")

if __name__ == "__main__":
    main()

