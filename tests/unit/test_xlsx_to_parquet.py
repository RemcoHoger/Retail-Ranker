"""Unit tests for ``scripts/xlsx_to_parquet.py``.

Covers object-column normalization, multi-sheet combination with ``fiscal_year``
tagging, Parquet serialization round-trips, error handling, path-traversal guards,
and large-dataset behavior.

Dependencies:
    - ``pytest``, ``pandas``, ``pyarrow``, and ``unittest.mock``.
"""

from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from scripts.xlsx_to_parquet import (
    FISCAL_YEAR_COLUMN,
    OUTPUT_FILENAME,
    combine_sheets,
    convert_xlsx_to_parquet,
    main,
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


def test_normalize_object_columns_handles_all_null_and_non_object_columns():
    raw = pd.DataFrame(
        {
            "EmptyText": pd.Series([None, np.nan], dtype=object),
            "Quantity": [10, 20],
            "InvoiceDate": [datetime(2009, 12, 1), datetime(2010, 12, 1)],
        }
    )

    result = normalize_object_columns(raw)

    assert str(result["EmptyText"].dtype) == "string"
    assert result["EmptyText"].isna().all()
    assert result["Quantity"].tolist() == [10, 20]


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


def test_combine_sheets_handles_empty_sheet_alongside_populated_sheet():
    populated = pd.DataFrame({"Invoice": ["489434"], "Price": [6.95]})
    empty = pd.DataFrame({"Invoice": pd.Series([], dtype=object), "Price": pd.Series([], dtype=float)})

    combined = combine_sheets({"Year 2009-2010": populated, "Year 2010-2011": empty})

    assert len(combined) == 1
    assert combined[FISCAL_YEAR_COLUMN].tolist() == ["Year 2009-2010"]


def test_combine_sheets_raises_on_empty_mapping():
    with pytest.raises(ValueError, match="no sheets"):
        combine_sheets({})


def test_convert_xlsx_to_parquet_writes_valid_parquet_and_creates_output_dir(tmp_path: Path):
    source_file = tmp_path / "data.xlsx"
    source_file.write_bytes(b"placeholder")
    output_dir = tmp_path / "nested" / "processed"

    mock_sheets = {
        "Year 2009-2010": pd.DataFrame(
            {
                "Invoice": [489434, "C489449"],
                "Description": ["GLASS BALL", None],
                "Quantity": [12, -1],
                "Price": [6.95, 6.95],
            }
        ),
        "Year 2010-2011": pd.DataFrame(
            {
                "Invoice": [536365],
                "Description": ["HEART HOLDER"],
                "Quantity": [6],
                "Price": [2.55],
            }
        ),
    }

    with mock.patch("scripts.xlsx_to_parquet.pd.read_excel", return_value=mock_sheets) as mock_read:
        written_path = convert_xlsx_to_parquet(source_file, output_dir)

    mock_read.assert_called_once_with(source_file, sheet_name=None)
    assert written_path == output_dir / OUTPUT_FILENAME
    assert written_path.is_file()

    loaded = pd.read_parquet(written_path)
    assert len(loaded) == 3
    assert loaded[FISCAL_YEAR_COLUMN].tolist() == ["Year 2009-2010", "Year 2009-2010", "Year 2010-2011"]
    assert loaded["Invoice"].tolist() == ["489434", "C489449", "536365"]
    assert pd.isna(loaded["Description"].iloc[1])


def test_convert_xlsx_to_parquet_handles_large_dataset(tmp_path: Path):
    source_file = tmp_path / "large.xlsx"
    source_file.write_bytes(b"placeholder")
    row_count = 25_000

    mock_sheets = {
        "Year 2009-2010": pd.DataFrame({"Invoice": range(row_count), "Price": np.full(row_count, 1.5)}),
        "Year 2010-2011": pd.DataFrame(
            {"Invoice": [f"A{i}" for i in range(row_count)], "Price": np.full(row_count, 2.5)}
        ),
    }

    with mock.patch("scripts.xlsx_to_parquet.pd.read_excel", return_value=mock_sheets):
        written_path = convert_xlsx_to_parquet(source_file, tmp_path / "out")

    loaded = pd.read_parquet(written_path)
    assert len(loaded) == row_count * 2
    assert loaded[FISCAL_YEAR_COLUMN].value_counts().to_dict() == {
        "Year 2009-2010": row_count,
        "Year 2010-2011": row_count,
    }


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


def test_main_uses_paths_config():
    with mock.patch("scripts.xlsx_to_parquet.convert_xlsx_to_parquet") as mock_convert:
        main()

    mock_convert.assert_called_once_with("data/raw/data.xlsx", "data/processed")
