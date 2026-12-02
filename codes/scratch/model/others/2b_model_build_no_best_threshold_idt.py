import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import roc_curve
import warnings
warnings.filterwarnings("ignore", category=UserWarning)



# ==========================================
# 1. Load Data & Environment Setup
# ==========================================
# ==========================================
# CORE SETTINGS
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
    "Avg_Head_Fix_Dur": "Avg. head fixation duration",   # 兼容不同命名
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
# PATHS
# ==========================================

DATA_PATH = (
    THESIS_DIR + f"/"
    f"thesis_codes/outputs/model/data_prep_idt/"
    f"{MODALITY}/"
    f"master_prediction_data_{BUFFER_S}.csv"
)

SAVE_DIR = (
    THESIS_DIR + f"/"
    f"thesis_codes/outputs/model/results_idt/"
    f"{MODALITY}/"
    f"buf{BUFFER_S}"
)

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)
if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)

# Set plotting style for academic publication
plt.style.use('seaborn-v0_8-muted')
sns.set_context("talk")

df = pd.read_csv(DATA_PATH)

# # Automatically get numerical columns as features, excluding 'Target'
# X = df.drop(columns=['Target']).select_dtypes(include=[np.number])
# y = df['Target']
# features = X.columns.tolist()

# MODIFIED: 显式提取 Participant 作为分组依据
groups = df['Participant']
# MODIFIED: 特征 X 必须删掉 Participant 字符串列，y 是目标
X = df.drop(columns=['Target', 'Participant']).select_dtypes(include=[np.number])
y = df['Target']
features = X.columns.tolist()

# print(f"--- Modeling Preparation ---")
# print(f"Total Samples: {len(df)}")
# print(f"Number of Features: {len(features)}")
# print(f"Feature List: {features}")
# print(f"Label Distribution: High(1)={sum(y==1)}, Low(0)={sum(y==0)}\n")

print(f"--- Modeling Preparation (LNSO Mode) ---")
print(f"Total Samples: {len(df)}")
print(f"Total Participants: {groups.nunique()}") # NEW: 打印总人数
print(f"Feature List: {features}")
print(f"Label Distribution: High(1)={sum(y==1)}, Low(0)={sum(y==0)}\n")

# ==========================================
# 2. Data Splitting & Scaling
# ==========================================
# # stratify=y ensures consistent label distribution between train and test sets
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )
#
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

from sklearn.model_selection import GroupShuffleSplit
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
groups_train = groups.iloc[train_idx] # 训练集内部的人头信息


# ==========================================
# 3. Define Models to Compare
# ==========================================
# 计算正负样本比例，用于 XGBoost 的平衡权重
ratio = sum(y == 0) / sum(y == 1)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=500, class_weight='balanced', random_state=42, n_jobs=-1
    ),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=5,
        scale_pos_weight=ratio,  # 处理类别不平衡
        random_state=42, eval_metric='logloss'
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=100, learning_rate=0.05,
        class_weight='balanced',  # 处理类别不平衡
        importance_type='gain', random_state=42, verbosity=-1
    )
}


# ==========================================
# 4. Loop through Models for CV & Final Evaluation
# ==========================================
comparison_results = []
roc_plot_data = []  # 用于存储绘图数据

for name, model in models.items():
    print(f"\n>>> Evaluating Model: {name}")

    # --- A. Group Cross-Validation (LNSO) ---
    cv = StratifiedGroupKFold(n_splits=5)
    cv_scores = []

    for c_train_idx, c_val_idx in cv.split(X_train, y_train, groups=groups_train):
        curr_X_train_raw, curr_y_train = X_train.iloc[c_train_idx], y_train.iloc[c_train_idx]
        curr_X_val_raw, curr_y_val = X_train.iloc[c_val_idx], y_train.iloc[c_val_idx]

        fold_scaler = StandardScaler()
        # 转回 DataFrame 消除 Warning
        curr_X_train_df = pd.DataFrame(fold_scaler.fit_transform(curr_X_train_raw), columns=features)
        curr_X_val_df = pd.DataFrame(fold_scaler.transform(curr_X_val_raw), columns=features)

        model.fit(curr_X_train_df, curr_y_train)
        cv_scores.append(model.score(curr_X_val_df, curr_y_val))

    mean_cv_acc = np.mean(cv_scores)

    # --- B. Final Training & Test (保留 0.5 并计算 Best Threshold) ---
    final_scaler = StandardScaler()
    X_train_full_df = pd.DataFrame(final_scaler.fit_transform(X_train), columns=features)
    X_test_full_df = pd.DataFrame(final_scaler.transform(X_test), columns=features)

    model.fit(X_train_full_df, y_train)

    # 1. 默认预测 (Scikit-learn 默认使用 0.5 阈值)
    y_pred_default = model.predict(X_test_full_df)
    default_acc = accuracy_score(y_test, y_pred_default)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_default)

    plt.figure(figsize=(5, 4))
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
    plt.title(f'Confusion Matrix - {name}')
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

    # Probability prediction for ROC analysis
    y_prob = model.predict_proba(X_test_full_df)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    test_auc = roc_auc_score(y_test, y_prob)

    print(f"[{name}] Done.")
    print(f"   - Test Accuracy: {default_acc:.4f}")
    print(f"   - ROC-AUC: {test_auc:.4f}")

    # 存入详细结果
    comparison_results.append({
        'Model': name,
        'CV_Accuracy': mean_cv_acc,
        'Test_Accuracy': default_acc,
        'AUC': test_auc
    })

    # 存储绘图数据
    roc_plot_data.append({
        'name': name,
        'fpr': fpr,
        'tpr': tpr,
        'auc': test_auc
    })

    # --- C. Feature Importance ---
    if hasattr(model, 'feature_importances_'):
        fi_df = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        }).sort_values(
            by='Importance',
            ascending=False
        )

        fi_df["Feature"] = fi_df["Feature"].replace(feature_name_map)

        # 保存 csv
        fi_df.to_csv(
            os.path.join(
                SAVE_DIR,
                f"feature_importance_{name.replace(' ', '_')}.csv"
            ),
            index=False
        )

        # ======================================
        # Plot Top Feature Importance
        # ======================================

        # ======================================
        # Plot Full Feature Importance
        # ======================================

        # 根据 feature 数量动态调整高度
        fig_height = max(8, len(fi_df) * 0.35)

        plt.figure(figsize=(12, fig_height))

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

        plt.xlabel('Importance Score')
        plt.ylabel('Feature')

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                SAVE_DIR,
                f"feature_importance_plot_{name.replace(' ', '_')}.png"
            ),
            dpi=300,
            bbox_inches='tight'
        )

        plt.close()

# ==========================================
# 5. Summary & Academic Visualization
# ==========================================
report_df = pd.DataFrame(comparison_results)
report_df.to_csv(os.path.join(SAVE_DIR, "detailed_model_comparison.csv"), index=False)
print("\n--- Final Model Comparison Report ---")
print(report_df)

# 1. 绘制三模型对比 ROC 曲线图
plt.figure(figsize=(10, 8))
colors = ['#E67E22', '#27AE60', '#2980B9']

for i, data in enumerate(roc_plot_data):
    plt.plot(data['fpr'], data['tpr'], color=colors[i], lw=3,
             label=f'{data["name"]} (AUC = {data["auc"]:.2f})')

plt.plot([0, 1], [0, 1], color='grey', lw=1, linestyle='--')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.title('Multi-Model ROC Analysis with Optimal Thresholds')
plt.legend(loc="lower right")
plt.grid(alpha=0.2)
plt.savefig(os.path.join(SAVE_DIR, "combined_roc_plot.png"), dpi=300)
plt.show()

# 2. 绘制 Accuracy 提升对比图
plt.figure(figsize=(12, 6))
plot_acc_df = report_df.melt(
    id_vars='Model',
    value_vars=[
        'CV_Accuracy',
        'Test_Accuracy'
    ],
    var_name='Metric',
    value_name='Accuracy'
)
plot_acc_df['Metric'] = plot_acc_df['Metric'].replace({
    'CV_Accuracy': 'Cross-validation',
    'Test_Accuracy': 'Held-out test'
})

ax = sns.barplot(
    x='Model',
    y='Accuracy',
    hue='Metric',
    data=plot_acc_df,
    palette='muted'
)

# 在柱子顶部显示 Accuracy
for container in ax.containers:
    ax.bar_label(
        container,
        fmt='%.3f',
        padding=3,
        fontsize=14,
        fontweight='bold'
    )
# sns.barplot(x='Model', y='Accuracy', hue='Metric', data=plot_acc_df, palette='muted')
#
# plt.figure(figsize=(12, 6))
#
# plot_acc_df = report_df.melt(
#     id_vars='Model',
#     value_vars=['CV_Accuracy', 'Test_Accuracy'],
#     var_name='Metric',
#     value_name='Accuracy'
# )
#
# ax = sns.barplot(
#     x='Model',
#     y='Accuracy',
#     hue='Metric',
#     data=plot_acc_df,
#     palette='muted'
# )

plt.title("Model Accuracy Comparison")
plt.ylim(0, 1.1)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "accuracy_gain_comparison.png"), dpi=300)