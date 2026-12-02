import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import OUTPUTS_DIR, THESIS_DIR  # noqa: E402
from pathlib import Path
import pandas as pd


def data_clean_idt(df):

    # -----------------------------
    # 1. Video interval
    # -----------------------------
    start = df.loc[
        df["Event"] == "VideoStimulusStart",
        "Recording timestamp"
    ].iloc[0]

    end = df.loc[
        df["Event"] == "VideoStimulusEnd",
        "Recording timestamp"
    ].iloc[0]

    df_video = df[
        (df["Recording timestamp"] >= start) &
        (df["Recording timestamp"] <= end)
    ].copy()

    df_video["Video_Start_TS"] = start
    df_video["Video_End_TS"] = end

    # -----------------------------
    # 2. Valid gaze samples
    # -----------------------------
    df_valid = df_video.query(
        "`Validity right` == 'Valid' or `Validity left` == 'Valid'"
    ).copy()

    # IDT needs the original gaze samples.
    # Do NOT filter by Tobii's Eye movement type.

    # Make sure gaze coordinates are numeric
    df_valid["Gaze point X"] = pd.to_numeric(
        df_valid["Gaze point X"],
        errors="coerce"
    )

    df_valid["Gaze point Y"] = pd.to_numeric(
        df_valid["Gaze point Y"],
        errors="coerce"
    )

    # IDT cannot use samples without gaze coordinates
    df_valid = df_valid.dropna(
        subset=["Gaze point X", "Gaze point Y"]
    ).copy()

    # -----------------------------
    # 3. Story-condition alignment
    # -----------------------------
    mapping = {
        "Timeline1": "Kasteel_simpel",
        "Timeline6": "Stad_complex"
    }

    if "Timeline name" in df_valid.columns:
        df_valid["Timeline name"] = (
            df_valid["Timeline name"].replace(mapping)
        )

    # -----------------------------
    # 4. Date
    # -----------------------------
    df_valid["Recording date"] = pd.to_datetime(
        df_valid["Recording date"]
    ).dt.strftime("%Y-%m-%d")

    return df_valid


def main():

    input_folder = Path(
        THESIS_DIR + "/"
        "data/Raw data final - gaze/Data export - "
        "Masterproef_Logopedie"
    )

    output_folder = Path(
        OUTPUTS_DIR + "/gaze_learn_processing/gaze_idt_input"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    gaze_files = sorted(
        input_folder.rglob("*.parquet")
    )

    for n, f in enumerate(gaze_files):

        print(f"{n + 1}/{len(gaze_files)}: {f.name}")

        df = pd.read_parquet(f)

        df_cleaned = data_clean_idt(df)

        output_path = (
            output_folder /
            f"{f.stem}_idt_input.parquet"
        )

        df_cleaned.to_parquet(output_path)

        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()