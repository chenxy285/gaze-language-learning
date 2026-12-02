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
    f"{MODALITY}/"
    f"buf{BUFFER_S}"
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
# 5. Outer Train / Test Split
# ==========================================

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    gss.split(
        X,
        y,
        groups=groups
    )
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

groups_train = groups.iloc[train_idx]


print("--- Outer Train/Test Split ---")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Training participants: {groups_train.nunique()}")
print(f"Test participants: {groups.iloc[test_idx].nunique()}")


# ==========================================
# 6. Define Models
# ==========================================

# Positive/negative class ratio for XGBoost
# ratio = sum(y == 0) / sum(y == 1)
ratio = sum(y_train == 0) / sum(y_train == 1)

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        scale_pos_weight=ratio,
        random_state=42,
        eval_metric='logloss'
    ),

    "LightGBM": lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        class_weight='balanced',
        importance_type='gain',
        random_state=42,
        verbosity=-1
    )
}


# ==========================================
# 7. Function:
#    Find Best Threshold
# ==========================================

def find_best_threshold(y_true, y_prob):

    # Candidate thresholds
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

    return best_threshold, best_accuracy


# ==========================================
# 8. Model Evaluation
# ==========================================

comparison_results = []

roc_plot_data = []


for name, model in models.items():

    print("\n==========================================")
    print(f">>> Evaluating Model: {name}")
    print("==========================================")


    # ======================================
    # A. 5-Fold Grouped Cross-Validation
    # ======================================

    cv = StratifiedGroupKFold(
        n_splits=5
    )

    cv_scores = []

    # Store Out-of-Fold probabilities
    # for every training observation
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
        # Train model
        # -------------------------------

        model.fit(
            curr_X_train_df,
            curr_y_train
        )


        # -------------------------------
        # Default CV prediction
        # threshold = 0.5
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


        # -------------------------------
        # Save OOF probabilities
        # -------------------------------

        oof_prob[c_val_idx] = fold_prob


        print(
            f"Fold {fold}: "
            f"Accuracy = {fold_accuracy:.4f}"
        )


    # ======================================
    # Mean CV Accuracy @ threshold 0.5
    # ======================================

    mean_cv_acc = np.mean(
        cv_scores
    )


    # ======================================
    # B. Find Best Threshold
    #    Using ONLY training OOF predictions
    # ======================================

    best_threshold, oof_best_acc = (
        find_best_threshold(
            y_train.to_numpy(),
            oof_prob
        )
    )


    print("\n--- Threshold Optimisation ---")

    print(
        f"Default threshold: 0.50"
    )

    print(
        f"Best threshold: "
        f"{best_threshold:.2f}"
    )

    print(
        f"OOF Accuracy @ 0.50: "
        f"{mean_cv_acc:.4f}"
    )

    print(
        f"OOF Accuracy @ best threshold: "
        f"{oof_best_acc:.4f}"
    )


    # ======================================
    # C. Final Model
    #    Train using ALL 80% training data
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


    # Re-train on the complete training set
    model.fit(
        X_train_full_df,
        y_train
    )


    # ======================================
    # D. Test Probability
    # ======================================

    y_prob = model.predict_proba(
        X_test_full_df
    )[:, 1]


    # ======================================
    # E. Test Accuracy @ 0.5
    # ======================================

    y_pred_default = (
        y_prob >= 0.5
    ).astype(int)

    default_acc = accuracy_score(
        y_test,
        y_pred_default
    )


    # ======================================
    # F. Test Accuracy @ Best Threshold
    # ======================================

    y_pred_best = (
        y_prob >= best_threshold
    ).astype(int)

    best_acc = accuracy_score(
        y_test,
        y_pred_best
    )


    # ======================================
    # G. Confusion Matrix
    #    Using Best Threshold
    # ======================================

    cm = confusion_matrix(
        y_test,
        y_pred_best
    )


    plt.figure(
        figsize=(5, 4)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Low', 'High'],
        yticklabels=['Low', 'High']
    )

    plt.xlabel('Predicted')
    plt.ylabel('Actual')

    plt.title(
        f'Confusion Matrix - {name}\n'
        f'Threshold = {best_threshold:.2f}'
    )

    plt.tight_layout()


    plt.savefig(
        os.path.join(
            SAVE_DIR,
            f"confusion_matrix_{name.replace(' ', '_')}.png"
        ),
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()
    plt.close()


    # ======================================
    # H. ROC-AUC
    #    Threshold-independent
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
    # I. Print Results
    # ======================================

    print("\n--- Final Test Results ---")

    print(
        f"[{name}]"
    )

    print(
        f"   - Test Accuracy @ 0.50: "
        f"{default_acc:.4f}"
    )

    print(
        f"   - Best Threshold: "
        f"{best_threshold:.2f}"
    )

    print(
        f"   - Test Accuracy @ Best Threshold: "
        f"{best_acc:.4f}"
    )

    print(
        f"   - ROC-AUC: "
        f"{test_auc:.4f}"
    )


    # ======================================
    # J. Save Results
    # ======================================

    comparison_results.append({

        'Model': name,

        # CV performance with default threshold
        'CV_Accuracy_0.5': mean_cv_acc,

        # Training-side threshold optimisation
        'OOF_Best_Accuracy': oof_best_acc,

        'Best_Threshold': best_threshold,

        # Final held-out test
        'Test_Accuracy_0.5': default_acc,

        'Test_Accuracy_Best_Threshold': best_acc,

        # Threshold-independent
        'AUC': test_auc
    })


    # ======================================
    # K. Store ROC data
    # ======================================

    roc_plot_data.append({

        'name': name,

        'fpr': fpr,

        'tpr': tpr,

        'auc': test_auc
    })


    # ======================================
    # L. Feature Importance
    # ======================================

    if hasattr(
        model,
        'feature_importances_'
    ):

        fi_df = pd.DataFrame({

            'Feature': features,

            'Importance':
                model.feature_importances_

        }).sort_values(
            by='Importance',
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
                f"{name.replace(' ', '_')}.csv"
            ),
            index=False
        )


        # -------------------------------
        # Plot
        # -------------------------------

        fig_height = max(
            8,
            len(fi_df) * 0.35
        )

        plt.figure(
            figsize=(12, fig_height)
        )


        sns.barplot(
            data=fi_df,
            x='Importance',
            y='Feature',
            palette='viridis'
        )


        plt.title(
            f'Full Feature Importance - {name}',
            fontsize=16,
            fontweight='bold'
        )

        plt.xlabel(
            'Importance Score'
        )

        plt.ylabel(
            'Feature'
        )

        plt.tight_layout()


        plt.savefig(
            os.path.join(
                SAVE_DIR,
                f"feature_importance_plot_"
                f"{name.replace(' ', '_')}.png"
            ),
            dpi=300,
            bbox_inches='tight'
        )

        plt.close()


# ==========================================
# 9. Summary
# ==========================================

report_df = pd.DataFrame(
    comparison_results
)


report_df.to_csv(
    os.path.join(
        SAVE_DIR,
        "detailed_model_comparison.csv"
    ),
    index=False
)


print(
    "\n--- Final Model Comparison Report ---"
)

print(
    report_df.to_string(
        index=False
    )
)


# ==========================================
# 10. ROC Curves
# ==========================================

plt.figure(
    figsize=(10, 8)
)


colors = [
    '#E67E22',
    '#27AE60',
    '#2980B9'
]


for i, data in enumerate(
    roc_plot_data
):

    plt.plot(
        data['fpr'],
        data['tpr'],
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
    color='grey',
    lw=1,
    linestyle='--'
)


plt.xlabel(
    'False Positive Rate (1 - Specificity)'
)

plt.ylabel(
    'True Positive Rate (Sensitivity)'
)

plt.title(
    'Multi-Model ROC Analysis'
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
        "combined_roc_plot.png"
    ),
    dpi=300
)

plt.show()


# ==========================================
# 11. Accuracy Comparison
# ==========================================

plt.figure(
    figsize=(13, 6)
)


plot_acc_df = report_df.melt(
    id_vars='Model',

    value_vars=[
        'CV_Accuracy_0.5',
        'Test_Accuracy_0.5',
        'Test_Accuracy_Best_Threshold'
    ],

    var_name='Metric',

    value_name='Accuracy'
)


plot_acc_df['Metric'] = (
    plot_acc_df['Metric'].replace({

        'CV_Accuracy_0.5':
            'Cross-validation @ 0.5',

        'Test_Accuracy_0.5':
            'Held-out test @ 0.5',

        'Test_Accuracy_Best_Threshold':
            'Held-out test @ best threshold'
    })
)


ax = sns.barplot(
    x='Model',
    y='Accuracy',
    hue='Metric',
    data=plot_acc_df,
    palette='muted'
)


# Display values above bars
for container in ax.containers:

    ax.bar_label(
        container,
        fmt='%.3f',
        padding=3,
        fontsize=12,
        fontweight='bold'
    )


plt.title(
    "Model Accuracy Comparison"
)

plt.ylim(
    0,
    1.1
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc='upper left'
)

plt.tight_layout()


plt.savefig(
    os.path.join(
        SAVE_DIR,
        "accuracy_gain_comparison.png"
    ),
    dpi=300
)

plt.show()