import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())))
from config import THESIS_DIR  # noqa: E402
from pathlib import Path
import pandas as pd

excel_folder = Path(
    THESIS_DIR + "/data/Raw data final - gaze/Data export - Masterproef_Logopedie"
)

parquet_folder = excel_folder / "parquet_export"
parquet_folder.mkdir(exist_ok=True)

# --- 删除了原本检查 'done' 文件的逻辑，以实现强制重新转换 ---

converted = 0
errors = 0

for excel_file in excel_folder.glob("*.xlsx"):

    # 跳过 Excel 临时文件
    if excel_file.name.startswith("~$"):
        continue

    try:
        print(f"正在转换并覆盖: {excel_file.name}")

        # 读取 Excel
        df = pd.read_excel(excel_file, engine="openpyxl")

        # 定义输出路径
        parquet_file = parquet_folder / (excel_file.stem + ".parquet")

        # 写入 Parquet (如果已存在会直接覆盖)
        df.to_parquet(
            parquet_file,
            engine="pyarrow",
            index=False,
            compression="snappy"
        )

        converted += 1

    except Exception as e:
        print(f"转换失败: {excel_file.name}")
        print(f"错误原因: {e}")
        errors += 1
        continue

print(f"\n转换完成！")
print(f"成功转换/覆盖文件数: {converted}")
print(f"失败文件数: {errors}")
print(f"当前目录总 Parquet 文件数: {len(list(parquet_folder.glob('*.parquet')))}")