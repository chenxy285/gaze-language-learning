import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib.lines as mlines

# --- 全局统一样式配置 ---
TITLE_FONT_SIZE = 28
LABEL_FONT_SIZE = 24
ANNOTATE_FONT_SIZE = 20
COLOR_MEAN_DEFAULT = 'darkgreen'  # 用于总分图 (YlGn)
COLOR_MEDIAN = '#4d4d4d'  # 深灰色


HUE_ORDER = ['Simple', 'Complex']

def add_custom_legend(ax, mean_color):
    """为图表添加统一的 Mean/Median 图例"""
    handles, labels = ax.get_legend_handles_labels()

    # 统一 Mean 的图例标记
    mean_h = mlines.Line2D([], [], color=mean_color, marker='_', linestyle='None',
                           markersize=20, markeredgewidth=3, label='Mean')
    median_h = mlines.Line2D([], [], color=COLOR_MEDIAN, marker='_', linestyle='None',
                             markersize=20, markeredgewidth=2, label='Median')

    handles.extend([mean_h, median_h])
    labels.extend(['Mean', 'Median'])

    # 修正图例位置，使其在所有图中更加对齐
    ax.legend(handles=handles, labels=labels,
              loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=20, borderaxespad=0)


# def plot_score_summary(df, score_name, output_dir):
#     """展示每个视频的 Total Score 分布 (绿色系)"""
#     sns.set_theme(style="whitegrid")
#     plt.figure(figsize=(12, 7))
#
#     file_summary = df.drop_duplicates(subset=['File_name']).copy()
#
#     mapping = {'simpel': 'Simple', 'complex': 'Complex', 'piraat': 'Piraat', 'stad': 'Stad', 'kasteel': 'Kasteel'}
#     file_summary['Condition'] = file_summary['Condition'].replace(mapping)
#     file_summary['Story'] = file_summary['Story'].replace(mapping)
#
#     # 修正：指定 hue_order 确保 Simple 总是在左边
#     ax = sns.boxplot(
#         data=file_summary, x='Story', y=score_name, hue='Condition',
#         hue_order=HUE_ORDER,
#         palette="YlGn", showfliers=False, width=0.6, boxprops=dict(alpha=.6),
#         medianprops={'color': COLOR_MEDIAN, 'linewidth': 2}
#     )
#
#     sns.stripplot(
#         data=file_summary, x='Story', y=score_name, hue='Condition',
#         hue_order=HUE_ORDER,
#         dodge=True, palette="YlGn", alpha=0.3, jitter=True, legend=False
#     )
#
#     stats = file_summary.groupby(['Story', 'Condition'])[score_name].agg(['mean']).reset_index()
#     stories = file_summary['Story'].unique()
#
#     for i, story in enumerate(stories):
#         # 修正：遍历统一的 HUE_ORDER 确保计算位置正确
#         for j, cond in enumerate(HUE_ORDER):
#             row = stats[(stats['Story'] == story) & (stats['Condition'] == cond)]
#             if not row.empty:
#                 m_val = row['mean'].iloc[0]
#                 x_center = i - 0.2 if j == 0 else i + 0.2
#
#                 ax.hlines(y=m_val, xmin=x_center - 0.12, xmax=x_center + 0.12,
#                           colors=COLOR_MEAN_DEFAULT, lw=3, zorder=5)
#                 ax.annotate(f'{m_val:.2f}', xy=(x_center, m_val), xytext=(0, 7),
#                             textcoords='offset points', ha='center', va='bottom',
#                             fontsize=ANNOTATE_FONT_SIZE, fontweight='bold', color=COLOR_MEAN_DEFAULT)
#
#     add_custom_legend(ax, COLOR_MEAN_DEFAULT)
#     display_title = score_name.replace("_", " ").replace("verbale", "verbal").replace("Totale", "Total").title()
#     plt.title(f'Learning score summary: {display_title}', fontsize=TITLE_FONT_SIZE, pad=20)
#     plt.ylabel('Score', fontsize=LABEL_FONT_SIZE)
#     plt.xlabel('Story', fontsize=LABEL_FONT_SIZE)
#     ax.tick_params(axis='both', labelsize=18)
#     plt.ylim(0, file_summary[score_name].max() * 1.3)
#     sns.despine()
#
#     os.makedirs(output_dir, exist_ok=True)
#     save_path = os.path.join(output_dir, f'summary_{score_name.lower()}.png')
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()
def plot_score_summary(df, score_name, output_dir):
    """Plot total verbal score without separating Simple/Complex."""
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 7))

    file_summary = df.drop_duplicates(subset=['File_name']).copy()

    mapping = {
        'piraat': 'Piraat',
        'stad': 'Stad',
        'kasteel': 'Kasteel'
    }
    file_summary['Story'] = file_summary['Story'].replace(mapping)

    stories_order = ['Kasteel', 'Stad', 'Piraat']

    palette_name = "YlGn"
    box_color = sns.color_palette(palette_name, 6)[2]
    unified_mean_color = sns.color_palette(palette_name, 6)[5]

    ax = sns.boxplot(
        data=file_summary,
        x='Story',
        y=score_name,
        order=stories_order,
        color=box_color,
        showfliers=False,
        width=0.5,
        boxprops=dict(alpha=.6),
        medianprops={
            'color': COLOR_MEDIAN,
            'linewidth': 2
        }
    )

    sns.stripplot(
        data=file_summary,
        x='Story',
        y=score_name,
        order=stories_order,
        color=box_color,
        alpha=0.3,
        jitter=True
    )

    stats = (
        file_summary
        .groupby('Story')[score_name]
        .agg(['mean', 'median'])
        .reset_index()
    )

    # stories_order = ['Kasteel', 'Stad', 'Piraat']

    for i, story in enumerate(stories_order):

        row = stats[stats['Story'] == story]
        if row.empty:
            continue

        mean_val = row['mean'].iloc[0]
        median_val = row['median'].iloc[0]

        ax.hlines(
            y=mean_val,
            xmin=i-0.12,
            xmax=i+0.12,
            colors=unified_mean_color,
            lw=3,
            zorder=5
        )

        ax.annotate(
            f'{mean_val:.2f}',
            xy=(i, mean_val),
            xytext=(0, 7),
            textcoords='offset points',
            ha='center',
            va='bottom',
            fontsize=ANNOTATE_FONT_SIZE,
            fontweight='bold',
            color=unified_mean_color
        )

        ax.annotate(
            f'{median_val:.2f}',
            xy=(i, median_val),
            xytext=(65, 0),  # 向右偏8个points
            textcoords='offset points',
            ha='left',
            va='center',
            fontsize=ANNOTATE_FONT_SIZE,
            fontweight='bold',
            color=COLOR_MEDIAN
        )

    mean_h = mlines.Line2D(
        [], [],
        color=unified_mean_color,
        marker='_',
        linestyle='None',
        markersize=20,
        markeredgewidth=3,
        label='Mean'
    )

    median_h = mlines.Line2D(
        [], [],
        color=COLOR_MEDIAN,
        marker='_',
        linestyle='None',
        markersize=20,
        markeredgewidth=2,
        label='Median'
    )

    ax.legend(
        handles=[mean_h, median_h],
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=20,
        borderaxespad=0
    )

    display_title = (
        score_name
        .replace("_", " ")
        .replace("verbale", "verbal")
        .replace("Totale", "Total")
        .title()
    )

    plt.title(
        f'Learning score summary: {display_title}',
        fontsize=TITLE_FONT_SIZE,
        pad=20
    )

    plt.ylabel('Score', fontsize=LABEL_FONT_SIZE)
    plt.xlabel('Story', fontsize=LABEL_FONT_SIZE)

    ax.tick_params(axis='both', labelsize=20)

    plt.ylim(0, file_summary[score_name].max() * 1.3)

    sns.despine()

    os.makedirs(output_dir, exist_ok=True)

    save_path = os.path.join(
        output_dir,
        f'summary_{score_name.lower()}.png'
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

# def plot_score_summary_words(df, story_name, word_cols, output_dir):
#     """为特定 Story 绘制其下属单词的分数分布 (黄橙棕色系)"""
#     sns.set_theme(style="whitegrid")
#     plt.figure(figsize=(12, 7))
#
#     palette_name = "YlOrBr"
#     unified_mean_color = sns.color_palette(palette_name, 6)[5]  # 取最深的棕色
#
#     df_plot = df.copy()
#     mapping_gen = {'simpel': 'Simple', 'complex': 'Complex', 'piraat': 'Piraat', 'stad': 'Stad', 'kasteel': 'Kasteel'}
#     df_plot['Condition'] = df_plot['Condition'].replace(mapping_gen)
#     df_plot['Story'] = df_plot['Story'].replace(mapping_gen)
#
#     current_story_name = story_name.title()
#     df_story = df_plot[df_plot['Story'] == current_story_name].copy()
#     if df_story.empty: return
#
#     df_long = df_story.melt(id_vars=['File_name', 'Condition'], value_vars=word_cols,
#                             var_name='Word_Idx', value_name='Score')
#
#     word_mapping = {
#         'Stad': {'verbale_score_1': 'Smusi', 'verbale_score_2': 'Naja', 'verbale_score_3': 'Jota'},
#         'Kasteel': {'verbale_score_1': 'Viro', 'verbale_score_2': 'Bowo', 'verbale_score_3': 'Klufy'},
#         'Piraat': {'verbale_score_1': 'Wefu', 'verbale_score_2': 'Bripa', 'verbale_score_3': 'Nopo'}
#     }
#     df_long['Word'] = df_long['Word_Idx'].map(word_mapping.get(current_story_name, {}))
#
#     # 修正：指定 hue_order 确保颜色和图例顺序一致
#     ax = sns.boxplot(
#         data=df_long, x='Word', y='Score', hue='Condition',
#         hue_order=HUE_ORDER,
#         palette=palette_name, showfliers=False, width=0.6, boxprops=dict(alpha=.6),
#         medianprops={'color': COLOR_MEDIAN, 'linewidth': 2}
#     )
#
#     sns.stripplot(
#         data=df_long, x='Word', y='Score', hue='Condition',
#         hue_order=HUE_ORDER,
#         dodge=True, palette=palette_name, alpha=0.3, jitter=True, legend=False
#     )
#
#     stats = df_long.groupby(['Word', 'Condition'])['Score'].agg(['mean']).reset_index()
#     words_order = [word_mapping[current_story_name][c] for c in word_cols]
#
#     for i, word in enumerate(words_order):
#         # 修正：遍历统一的 HUE_ORDER
#         for j, cond in enumerate(HUE_ORDER):
#             row = stats[(stats['Word'] == word) & (stats['Condition'] == cond)]
#             if not row.empty:
#                 m_val = row['mean'].iloc[0]
#                 x_center = i - 0.2 if j == 0 else i + 0.2
#
#                 ax.hlines(y=m_val, xmin=x_center - 0.12, xmax=x_center + 0.12,
#                           colors=unified_mean_color, lw=3, zorder=5)
#                 ax.annotate(f'{m_val:.2f}', xy=(x_center, m_val), xytext=(0, 7),
#                             textcoords='offset points', ha='center', va='bottom',
#                             fontsize=ANNOTATE_FONT_SIZE, fontweight='bold', color=unified_mean_color)
#
#     add_custom_legend(ax, unified_mean_color)
#
#     plt.title(f'Learning score summary: {current_story_name}', fontsize=TITLE_FONT_SIZE, pad=20)
#     plt.ylabel('Score', fontsize=LABEL_FONT_SIZE)
#     plt.xlabel('Words', fontsize=LABEL_FONT_SIZE)
#     ax.tick_params(axis='both', labelsize=18)
#     plt.ylim(0, df_long['Score'].max() * 1.3)
#     sns.despine()
#
#     os.makedirs(output_dir, exist_ok=True)
#     plt.savefig(os.path.join(output_dir, f'detail_{story_name.lower()}.png'), dpi=300, bbox_inches='tight')
#     plt.close()
def plot_score_summary_words(df, story_name, word_cols, output_dir):
    """Plot score distributions for words without separating Simple/Complex."""
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 7))

    palette_name = "YlOrBr"
    box_color = sns.color_palette(palette_name, 6)[2]
    unified_mean_color = sns.color_palette(palette_name, 6)[5]

    df_plot = df.copy()

    mapping_gen = {
        'piraat': 'Piraat',
        'stad': 'Stad',
        'kasteel': 'Kasteel'
    }
    df_plot['Story'] = df_plot['Story'].replace(mapping_gen)

    current_story_name = story_name.title()
    df_story = df_plot[df_plot['Story'] == current_story_name].copy()
    if df_story.empty:
        return

    df_long = df_story.melt(
        id_vars=['File_name'],
        value_vars=word_cols,
        var_name='Word_Idx',
        value_name='Score'
    )

    word_mapping = {
        'Stad': {
            'verbale_score_1': 'Smusi',
            'verbale_score_2': 'Naja',
            'verbale_score_3': 'Jota'
        },
        'Kasteel': {
            'verbale_score_1': 'Viro',
            'verbale_score_2': 'Bowo',
            'verbale_score_3': 'Klufy'
        },
        'Piraat': {
            'verbale_score_1': 'Wefu',
            'verbale_score_2': 'Bripa',
            'verbale_score_3': 'Nopo'
        }
    }

    difficulty_mapping = {
        "Bowo": "Easy",
        "Naja": "Easy",
        "Nopo": "Easy",

        "Viro": "Medium",
        "Jota": "Medium",
        "Wefu": "Medium",

        "Klufy": "Hard",
        "Smusi": "Hard",
        "Bripa": "Hard",
    }

    story_order = {
        "Kasteel": ["Bowo", "Viro", "Klufy"],
        "Stad": ["Naja", "Jota", "Smusi"],
        "Piraat": ["Nopo", "Wefu", "Bripa"]
    }

    df_long["Word"] = df_long["Word_Idx"].map(word_mapping[current_story_name])

    words_order = story_order[current_story_name]

    ax = sns.boxplot(
        data=df_long,
        x="Word",
        y="Score",
        order=words_order,
        color=box_color,
        showfliers=False,
        width=0.5,
        boxprops=dict(alpha=.6),
        medianprops={
            "color": COLOR_MEDIAN,
            "linewidth": 2
        }
    )

    sns.stripplot(
        data=df_long,
        x="Word",
        y="Score",
        order=words_order,
        color=box_color,
        alpha=0.3,
        jitter=True
    )

    stats = (
        df_long
        .groupby("Word")["Score"]
        .agg(["mean", "median"])
        .reset_index()
    )

    # words_order = [word_mapping[current_story_name][c] for c in word_cols]
    story_order = {
        "Kasteel": ["Bowo", "Viro", "Klufy"],
        "Stad": ["Naja", "Jota", "Smusi"],
        "Piraat": ["Nopo", "Wefu", "Bripa"]
    }

    words_order = story_order[current_story_name]

    for i, word in enumerate(words_order):
        mean_val = stats.loc[stats["Word"] == word, "mean"].iloc[0]
        median_val = stats.loc[stats["Word"] == word, "median"].iloc[0]

        ax.hlines(
            y=mean_val,
            xmin=i-0.12,
            xmax=i+0.12,
            colors=unified_mean_color,
            lw=3,
            zorder=5
        )

        ax.annotate(
            f"{mean_val:.2f}",
            xy=(i, mean_val),
            xytext=(0,7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=ANNOTATE_FONT_SIZE,
            fontweight="bold",
            color=unified_mean_color
        )

        ax.annotate(
            f'{median_val:.2f}',
            xy=(i, median_val),
            xytext=(65, 0),  # 向右偏8个points
            textcoords='offset points',
            ha='left',
            va='center',
            fontsize=ANNOTATE_FONT_SIZE,
            fontweight='bold',
            color=COLOR_MEDIAN
        )

    mean_h = mlines.Line2D(
        [], [],
        color=unified_mean_color,
        marker="_",
        linestyle="None",
        markersize=15,
        markeredgewidth=3,
        label="Mean"
    )

    median_h = mlines.Line2D(
        [], [],
        color=COLOR_MEDIAN,
        marker="_",
        linestyle="None",
        markersize=15,
        markeredgewidth=2,
        label="Median"
    )

    ax.legend(
        handles=[mean_h, median_h],
        loc="upper left",
        bbox_to_anchor=(1.02,1),
        fontsize=18,
        borderaxespad=0
    )

    plt.title(
        f"Learning score summary: {current_story_name}",
        fontsize=TITLE_FONT_SIZE,
        pad=20
    )

    plt.ylabel("Score", fontsize=LABEL_FONT_SIZE)
    plt.xlabel("Words", fontsize=LABEL_FONT_SIZE)

    ax.tick_params(axis='both', labelsize=20)

    ax.set_xticklabels(
        [
            f"{w}  ({difficulty_mapping[w]})"
            for w in words_order
        ],
        fontsize=18
    )

    # ax.set_xticklabels(
    #     words_order,
    #     fontsize=20
    # )
    #
    # for i, word in enumerate(words_order):
    #     ax.annotate(
    #         f"({difficulty_mapping[word]})",
    #         xy=(i, 0),
    #         xycoords=('data', 'axes fraction'),
    #         xytext=(28, -5),  # 向右偏一点
    #         textcoords='offset points',
    #         ha='left',
    #         va='top',
    #         fontsize=16,
    #         color='dimgray'
    #     )

    plt.ylim(0, df_long["Score"].max()*1.3)

    sns.despine()

    os.makedirs(output_dir, exist_ok=True)

    plt.savefig(
        os.path.join(output_dir, f"detail_{story_name.lower()}.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

if __name__ == "__main__":
    output_folder = OUTPUTS_DIR + '/data_analysis/visual/general'
    data_path = (OUTPUTS_DIR + '/gaze_learn_processing/features/'
                 'features_matched.csv')

    if os.path.exists(data_path):
        df_final_features = pd.read_csv(data_path)
        word_columns = ['verbale_score_1', 'verbale_score_2', 'verbale_score_3']

        plot_score_summary(df_final_features, 'Totale_verbale_score', output_folder)

        for story in ['kasteel', 'stad', 'piraat']:
            plot_score_summary_words(df_final_features, story, word_columns, output_folder)

        print(f'Figures saved at {output_folder}')
    else:
        print(f"❌ 数据文件不存在: {data_path}")