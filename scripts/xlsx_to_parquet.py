"""Convert the multi-sheet raw Excel workbook into a single Parquet file.

Reads all sheets from ``PathsConfig.raw_data_path``, tags each row with the originating
sheet name in a ``fiscal_year`` column, normalizes object columns to nullable strings
for PyArrow compatibility, and writes ``data.parquet`` into ``PathsConfig.processed_data_path``.

Dependencies:
    - ``pandas`` and ``pyarrow`` for DataFrame handling and Parquet serialization.
    - ``openpyxl`` (used by ``pandas.read_excel`` to read ``.xlsx`` workbooks).
    - ``configs.configs.PathsConfig`` for input and output paths.

Maintainer notes:
    - Performs format conversion only; no rows are dropped or filtered.
    - Mixed-type columns (such as ``Invoice`` and ``StockCode`` in Online Retail II)
      are converted to pandas nullable ``string`` dtype while preserving missing values.
    - The original excel file has multiple sheets, each representing a fiscal year. The
      sheet name is used to populate the ``fiscal_year`` column in the output Parquet file.
"""

from pathlib import Path

import pandas as pd

from configs.configs import PathsConfig

FISCAL_YEAR_COLUMN = "fiscal_year"
OUTPUT_FILENAME = "data.parquet"


def normalize_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with object columns cast to nullable strings.

    Missing values are preserved as ``pd.NA`` instead of being stringified to
    ``"None"`` or ``"nan"``.

    Args:
        df: Input DataFrame to normalize.

    Returns:
        A new DataFrame where every ``object`` column has pandas ``string`` dtype.
    """
    normalized = df.copy()
    for col in normalized.select_dtypes(include=["object"]).columns:
        series = normalized[col]
        normalized[col] = series.where(series.isna(), series.astype(str)).astype("string")
    return normalized


def combine_sheets(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Combine multiple workbook sheets into a single DataFrame with a ``fiscal_year`` column.

    Args:
        sheets: Mapping from sheet name to its DataFrame.

    Returns:
        A concatenated DataFrame with object columns normalized and a ``fiscal_year``
        column recording each row's originating sheet name.

    Raises:
        ValueError: If ``sheets`` is empty.
    """
    if not sheets:
        raise ValueError("Workbook contains no sheets.")

    frames: list[pd.DataFrame] = []
    for sheet_name, sheet_df in sheets.items():
        frame = normalize_object_columns(sheet_df)
        frame[FISCAL_YEAR_COLUMN] = pd.Series([sheet_name] * len(frame), index=frame.index, dtype="string")
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    return normalize_object_columns(combined)


def convert_xlsx_to_parquet(
    input_path: str | Path,
    output_dir: str | Path,
    output_filename: str = OUTPUT_FILENAME,
) -> Path:
    """Read an Excel workbook and write all sheets combined to a Parquet file.

    Args:
        input_path: Path to the source ``.xlsx`` file.
        output_dir: Directory in which the output Parquet file will be written.
            Created automatically if it does not exist.
        output_filename: File name for the Parquet output inside ``output_dir``.
            Must be a plain file name without directory separators.

    Returns:
        The path to the written Parquet file.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist or is not a file.
        ValueError: If ``output_filename`` is empty or contains path separators,
            or if the workbook contains no sheets.
    """
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(f"Input Excel file not found: {source}")

    if not output_filename or Path(output_filename).name != output_filename or output_filename in {".", ".."}:
        raise ValueError(f"Invalid output filename: {output_filename!r}")

    sheets = pd.read_excel(source, sheet_name=None)
    combined = combine_sheets(sheets)

    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination_path = destination_dir / output_filename
    combined.to_parquet(destination_path, index=False)
    return destination_path


def main() -> None:
    """Convert the configured raw Excel dataset into the processed Parquet file."""
    convert_xlsx_to_parquet(PathsConfig.raw_data_path, PathsConfig.processed_data_path)


if __name__ == "__main__":  # pragma: no cover
    main()
