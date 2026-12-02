import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR  # noqa: E402
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import ast


def format_formal_name(text):
    """
    Format feature names for plotting.
    """
    if pd.isna(text):
        return ""

    mapping = {
        "Peak_Rho": "Peak ($\\rho$)",
        "Latency_ms": "Latency (ms)"
    }

    if text in mapping:
        return mapping[text]

    return text.replace("_", " ").title()


def generate_ccf_plots(report_path, input_base, output_dir):

    # ===============================
    # Read statistical report
    # ===============================
    report = pd.read_csv(report_path)

    # Keep only significant comparisons
    report = report[
        report["Significance"] != "ns"
    ]

    # Keep only the comparison with the largest |Hedges' g|
    # for each feature
    report = report.loc[
        report.groupby("Feature")["Hedges_g"]
        .apply(lambda x: x.abs().idxmax())
    ].reset_index(drop=True)

    print(f"Found {len(report)} representative significant comparisons.")

    os.makedirs(output_dir, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # ===============================
    # Generate plots
    # ===============================
    for _, row in report.iterrows():

        buffer_folder = row["Source_Buffer"]
        analysis = row["Analysis_Type"]
        feature = row["Feature"]

        g_val = row["Hedges_g"]
        p_val = row["P_Value"]
        power = row["Post_Hoc_Power"]

        ########################################
        # Read raw comparison file
        ########################################

        file_path = os.path.join(
            input_base,
            buffer_folder,
            f"compare_ccf_{analysis}.csv"
        )

        if not os.path.exists(file_path):
            print(f"Missing file: {file_path}")
            continue

        raw = pd.read_csv(file_path)

        col_name = feature + "_raw"

        ########################################
        # Extract samples
        ########################################

        def extract_samples(group):

            samples = []

            rows = raw[
                raw["recallability_group"] == group
            ][col_name]

            for value in rows:

                if pd.isna(value) or value == "" or value == "[]":
                    continue

                try:
                    values = ast.literal_eval(
                        str(value).replace("nan", "None")
                    )

                    samples.extend(
                        [v for v in values if v is not None]
                    )

                except Exception:
                    continue

            return samples

        high = extract_samples("high")
        low = extract_samples("low")

        if len(high) == 0 or len(low) == 0:
            continue

        ########################################
        # Plot dataframe
        ########################################

        plot_df = pd.DataFrame({
            "Value": high + low,
            "Group":
                ["High recall"] * len(high)
                + ["Low recall"] * len(low)
        })

        ########################################
        # Title
        ########################################

        parts = analysis.split("_")

        score = parts[1].capitalize()
        grouping = parts[-1].capitalize()

        buffer = buffer_folder.replace("buffer_", "")

        title = (
            f"{format_formal_name(feature)}\n"
            f"({score} | {grouping} | gesture buffer {buffer}s)"
        )

        ########################################
        # Plot
        ########################################

        plt.figure(figsize=(5, 6))

        sns.boxplot(
            data=plot_df,
            x="Group",
            y="Value",
            palette="Set2",
            width=0.5,
            showfliers=False
        )

        sns.stripplot(
            data=plot_df,
            x="Group",
            y="Value",
            color=".3",
            size=4,
            alpha=0.4,
            jitter=True
        )

        plt.title(title, fontsize=11, pad=10)

        plt.ylabel("Value", fontsize=10)

        plt.xlabel(
            f"$g$={g_val:.2f}, "
            f"$p$={p_val:.4f}, "
            f"power={power:.2f}",
            fontsize=10
        )

        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)

        plt.tight_layout()

        ########################################
        # Save
        ########################################

        save_name = (
            f"{buffer_folder}_{analysis}_{feature}.png"
        )

        plt.savefig(
            os.path.join(output_dir, save_name),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Generated: {save_name}")


if __name__ == "__main__":

    CCF_REPORT = OUTPUTS_DIR + "/time_series_analysis/ccf_statistical_report.csv"

    CCF_INPUT_BASE = OUTPUTS_DIR + "/time_series_analysis/ccf_by_group/"

    CCF_OUTPUT_DIR = OUTPUTS_DIR + "/time_series_analysis/visual/stats_test_plots/"

    generate_ccf_plots(
        CCF_REPORT,
        CCF_INPUT_BASE,
        CCF_OUTPUT_DIR
    )