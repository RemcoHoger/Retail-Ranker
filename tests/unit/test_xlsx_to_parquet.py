"""Unit tests for ``scripts/xlsx_to_parquet.py``.

Covers object-column normalization, multi-sheet combination with ``fiscal_year``
tagging, missing-input errors, and path-traversal guards.

Dependencies:
    - ``pytest``, ``numpy``, and ``pandas``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.xlsx_to_parquet import (
    FISCAL_YEAR_COLUMN,
    combine_sheets,
    convert_xlsx_to_parquet,
    normalize_object_columns,
)


def test_normalize_object_columns_handles_mixed_types_and_preserves_nulls():
    raw = pd.DataFrame(
        {
            "Invoice": [489434, "C489449", None, np.nan],
            "Price": [6.95, 2.50, 1.00, 3.25],
        }
    )

    result = normalize_object_columns(raw)

    assert str(result["Invoice"].dtype) == "string"
    assert result["Invoice"].iloc[0] == "489434"
    assert result["Invoice"].iloc[1] == "C489449"
    assert pd.isna(result["Invoice"].iloc[2])
    assert pd.isna(result["Invoice"].iloc[3])
    assert result["Price"].dtype == np.float64
    assert raw["Invoice"].dtype == object


def test_combine_sheets_merges_sheets_and_adds_fiscal_year():
    sheet_one = pd.DataFrame({"Invoice": [489434, 489435], "StockCode": [85048, 22041], "Price": [6.95, 2.10]})
    sheet_two = pd.DataFrame({"Invoice": ["C536365"], "StockCode": ["85123A"], "Price": [2.55]})

    combined = combine_sheets({"Year 2009-2010": sheet_one, "Year 2010-2011": sheet_two})

    assert len(combined) == 3
    assert FISCAL_YEAR_COLUMN in combined.columns
    assert combined[FISCAL_YEAR_COLUMN].tolist() == ["Year 2009-2010", "Year 2009-2010", "Year 2010-2011"]
    assert str(combined["Invoice"].dtype) == "string"
    assert str(combined["StockCode"].dtype) == "string"
    assert combined["StockCode"].tolist() == ["85048", "22041", "85123A"]


def test_convert_xlsx_to_parquet_raises_for_missing_or_directory_input(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        convert_xlsx_to_parquet(tmp_path / "missing.xlsx", tmp_path / "out")

    with pytest.raises(FileNotFoundError):
        convert_xlsx_to_parquet(tmp_path, tmp_path / "out")


@pytest.mark.parametrize("bad_filename", ["", ".", "..", "../escape.parquet", "sub/data.parquet"])
def test_convert_xlsx_to_parquet_rejects_invalid_output_filename(tmp_path: Path, bad_filename: str):
    source_file = tmp_path / "data.xlsx"
    source_file.write_bytes(b"placeholder")

    with pytest.raises(ValueError, match="Invalid output filename"):
        convert_xlsx_to_parquet(source_file, tmp_path / "out", output_filename=bad_filename)
