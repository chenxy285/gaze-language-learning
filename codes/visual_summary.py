import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd

# ============================================
# Word level
# ============================================

df_word = pd.DataFrame(
    {
        "Basic gaze":[3,2,4,0],
        "AOI allocation":[3,1,4,0],
        "Synchrony":[1,1,1,0]
    },
    index=[
        "Easy",
        "Medium",
        "Hard",
        "Total"
    ]
)

# ============================================
# Grouping rule
# ============================================

df_group = pd.DataFrame(
    {
        "Basic gaze":[4,3,4],
        "AOI allocation":[2,5,1],
        "Synchrony":[1,2,0]
    },
    index=[
        "Mean",
        "Median",
        "Threshold 6"
    ]
)

# ============================================
# Gesture buffer
# ============================================

df_buffer = pd.DataFrame(
    {
        "Basic gaze":[4,2,4,2],
        "AOI allocation":[3,4,4,4],
        "Synchrony":[0,2,1,1]
    },
    index=[
        "0 s",
        "0.5 s",
        "1 s",
        "2 s"
    ]
)
# ========= 修改这里 ==========
save_dir = OUTPUTS_DIR + "/summary_figures"
os.makedirs(save_dir, exist_ok=True)

plot_settings = {
    "word_level": df_word,
    "grouping_rule": df_group,
    "gesture_buffer": df_buffer,
}

# =====================================

def plot_heatmap(df, name):

    fig, (ax_left, ax_heat) = plt.subplots(
        1,
        2,
        figsize=(7.2, 2.8),                 # 可以再调大，例如 (7.8,3.0)
        gridspec_kw={
            "width_ratios": [0.55, 1.55]    # 左边更窄，右边更宽
        }
    )

    # 左侧axis（你的圆圈部分）
    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(0, len(df))
    ax_left.invert_yaxis()

    # 根据你自己的代码画圆圈
    # -------------------------
    # for ...
    #     ax_left.scatter(...)
    # -------------------------

    ax_left.set_xticks([])
    ax_left.set_yticks(range(len(df)))
    ax_left.set_yticklabels(df.index, fontsize=12)

    for spine in ax_left.spines.values():
        spine.set_visible(False)

    # 热图
    sns.heatmap(
        df,
        cmap="Blues",
        linewidths=1.2,
        linecolor="white",
        cbar=False,
        square=True,              # 方块保持正方形
        annot=False,
        ax=ax_heat
    )

    ax_heat.set_xlabel("")
    ax_heat.set_ylabel("")
    ax_heat.tick_params(axis='x', labelsize=12)
    ax_heat.tick_params(axis='y', left=False, labelleft=False)

    # 整体更紧凑
    plt.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.95,
        bottom=0.18,
        wspace=0.01               # ★ 两部分几乎贴在一起
    )

    plt.savefig(
        os.path.join(save_dir, f"{name}.pdf"),
        dpi=600,
        bbox_inches="tight"
    )

    plt.savefig(
        os.path.join(save_dir, f"{name}.png"),
        dpi=600,
        bbox_inches="tight"
    )

    plt.close()


# 保存三张图
for name, df in plot_settings.items():
    plot_heatmap(df, name)

print("Done.")