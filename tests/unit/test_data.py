"""Unit tests for ``src/retail_ranker/data.py``.

Covers Parquet loading, column-name normalization, object-column cleaning
(including Int64 customer_id validation), invalid-row/column filtering,
administrative product filtering, row deduplication, and full pipeline
execution via ``main``.

Dependencies:
    - ``pytest``, ``polars``, ``datetime``, and ``pathlib``.
"""

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from retail_ranker.data import (
    clean_object_columns,
    deduplicate_rows,
    delete_invalid_rows_and_unecessary_columns,
    filter_administrative_products,
    load_data,
    main,
    normalize_column_names,
)


def test_load_data_reads_parquet_file(tmp_path: Path):
    expected = pl.DataFrame(
        {
            "Invoice": ["489434", "489435"],
            "StockCode": ["85048", "22041"],
            "Quantity": [12, 48],
            "Price": [6.95, 2.10],
            "fiscal_year": ["Year 2009-2010", "Year 2009-2010"],
        }
    )
    parquet_path = tmp_path / "data.parquet"
    expected.write_parquet(parquet_path)

    result = load_data(data_path=parquet_path)

    assert result.equals(expected)


def test_load_data_raises_when_file_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Parquet data file not found"):
        load_data(data_path=tmp_path / "missing.parquet")


def test_normalize_column_names_converts_to_snake_case():
    raw = pl.DataFrame(
        {
            "Invoice": ["489434"],
            "StockCode": ["85048"],
            "Customer ID": [13085.0],
            "InvoiceDate": ["12/01/2009 07:45"],
            "fiscal_year": ["Year 2009-2010"],
        }
    )

    result = normalize_column_names(raw)

    assert result.columns == ["invoice", "stock_code", "customer_id", "invoice_date", "fiscal_year"]
    assert result.shape == raw.shape


def test_normalize_column_names_handles_empty_frames_spaces_and_alphanumeric_boundaries():
    empty_with_cols = pl.DataFrame(
        {
            "Item2Code": pl.Series([], dtype=pl.Utf8),
            "already_snake": pl.Series([], dtype=pl.Int64),
            " Customer  ID ": pl.Series([], dtype=pl.Float64),
        }
    )
    result = normalize_column_names(empty_with_cols)
    assert result.columns == ["item2_code", "already_snake", "customer_id"]
    assert result.height == 0

    zero_col = pl.DataFrame()
    assert normalize_column_names(zero_col).equals(zero_col)


def test_clean_object_columns_cleans_strings_and_parses_string_dates():
    raw = pl.DataFrame(
        {
            "invoice": [" 489434 ", "489435 "],
            "description": ["  WHITE CHERRY LIGHTS  ", None],
            "invoice_date": ["12/01/2009 07:45", " 12/02/2010 14:30 "],
            "stock_code": [" 85048 ", "22041 "],
            "country": [" United Kingdom ", "France "],
            "quantity": [12, 6],
        }
    )

    result = clean_object_columns(raw)

    assert result["invoice"].to_list() == ["489434", "489435"]
    assert result["description"].to_list() == ["WHITE CHERRY LIGHTS", None]
    assert result["invoice_date"].dtype == pl.Datetime
    assert result["invoice_date"].to_list() == [
        datetime(2009, 12, 1, 7, 45),
        datetime(2010, 12, 2, 14, 30),
    ]
    assert result["stock_code"].dtype == pl.Utf8
    assert result["stock_code"].to_list() == ["85048", "22041"]
    assert result["country"].to_list() == ["United Kingdom", "France"]
    assert result["quantity"].to_list() == [12, 6]


def test_clean_object_columns_preserves_existing_datetime_and_casts_numeric_ids():
    dt = datetime(2009, 12, 1, 7, 45)
    raw = pl.DataFrame(
        {
            "invoice": [489434],
            "invoice_date": [dt],
            "stock_code": [85048],
        }
    )

    result = clean_object_columns(raw)

    assert result["invoice"].dtype == pl.Utf8
    assert result["invoice"].to_list() == ["489434"]
    assert result["invoice_date"].dtype == pl.Datetime
    assert result["invoice_date"].to_list() == [dt]
    assert result["stock_code"].dtype == pl.Utf8
    assert result["stock_code"].to_list() == ["85048"]


def test_clean_object_columns_handles_empty_frame_all_null_and_nullable_dates():
    raw = pl.DataFrame(
        {
            "description": pl.Series([], dtype=pl.Utf8),
            "invoice_date": pl.Series([], dtype=pl.Utf8),
            "stock_code": pl.Series([], dtype=pl.Int64),
        }
    )
    empty_result = clean_object_columns(raw)
    assert empty_result.height == 0
    assert empty_result["invoice_date"].dtype == pl.Datetime
    assert empty_result["stock_code"].dtype == pl.Utf8

    nullable = pl.DataFrame(
        {
            "invoice_date": ["12/01/2009 07:45", None],
            "stock_code": [85048, None],
        }
    )
    nullable_result = clean_object_columns(nullable)
    assert nullable_result["invoice_date"].to_list() == [datetime(2009, 12, 1, 7, 45), None]
    assert nullable_result["stock_code"].to_list() == ["85048", None]

    all_null = pl.DataFrame(
        {
            "invoice": [None, None],
            "description": [None, None],
            "stock_code": [None, None],
            "country": [None, None],
            "customer_id": [None, None],
            "invoice_date": [None, None],
        }
    )
    all_null_result = clean_object_columns(all_null)
    assert all_null_result["invoice"].dtype == pl.Utf8
    assert all_null_result["description"].dtype == pl.Utf8
    assert all_null_result["stock_code"].dtype == pl.Utf8
    assert all_null_result["country"].dtype == pl.Utf8
    assert all_null_result["country"].to_list() == [None, None]
    assert all_null_result["customer_id"].dtype == pl.Int64
    assert all_null_result["customer_id"].to_list() == [None, None]

    whole_float_cid = pl.DataFrame({"customer_id": pl.Series([13085.0, None, 14000.0], dtype=pl.Float64)})
    cleaned_cid = clean_object_columns(whole_float_cid)
    assert cleaned_cid["customer_id"].dtype == pl.Int64
    assert cleaned_cid["customer_id"].to_list() == [13085, None, 14000]

    int_cid = pl.DataFrame({"customer_id": pl.Series([13085, None, 14000], dtype=pl.Int64)})
    cleaned_int_cid = clean_object_columns(int_cid)
    assert cleaned_int_cid["customer_id"].dtype == pl.Int64
    assert cleaned_int_cid["customer_id"].to_list() == [13085, None, 14000]


@pytest.mark.parametrize(
    "bad_customer_ids",
    [
        [13085.5, None],
        [float("nan"), 13085.0],
        [float("inf")],
        [float("-inf")],
    ],
)
def test_clean_object_columns_rejects_fractional_or_non_finite_float_customer_ids(bad_customer_ids: list):
    df = pl.DataFrame({"customer_id": pl.Series(bad_customer_ids, dtype=pl.Float64)})
    with pytest.raises(ValueError, match="non-finite or fractional float values"):
        clean_object_columns(df)


def test_clean_object_columns_rejects_boolean_and_int64_overflow_customer_ids():
    bool_df = pl.DataFrame({"customer_id": pl.Series([True, False], dtype=pl.Boolean)})
    with pytest.raises(TypeError, match='Column "customer_id" cannot have Boolean dtype'):
        clean_object_columns(bool_df)

    for overflow_val in (1e30, -1e30, float(1 << 63)):
        overflow_df = pl.DataFrame({"customer_id": pl.Series([overflow_val], dtype=pl.Float64)})
        with pytest.raises(ValueError, match="outside the Int64 range"):
            clean_object_columns(overflow_df)


def test_delete_invalid_rows_and_unecessary_columns_filters_and_drops():
    dt = datetime(2009, 12, 1, 7, 45)
    raw = pl.DataFrame(
        {
            "invoice": ["489434", "C489449", "489435", "489436", "489437", None, "489438"],
            "stock_code": ["85048", "85048", "22041", "22042", "22043", "22044", "22045"],
            "description": ["GLASS BALL", "GLASS BALL", "FRAME", "CUP", "MUG", "BOWL", None],
            "quantity": [12, -1, 0, 5, 3, 2, 4],
            "invoice_date": [dt, dt, dt, dt, dt, dt, dt],
            "price": [6.95, 6.95, 2.10, 0.0, -1.0, 1.50, 3.00],
            "customer_id": [13085.0, 13085.0, 13085.0, 13085.0, 13085.0, 13085.0, None],
            "fiscal_year": ["Year 2009-2010"] * 7,
        }
    )

    result = delete_invalid_rows_and_unecessary_columns(raw)

    assert "fiscal_year" not in result.columns
    assert result.height == 2
    assert result["invoice"].to_list() == ["489434", "489438"]


def test_delete_invalid_rows_and_unecessary_columns_edge_cases():
    dt = datetime(2009, 12, 1, 7, 45)
    # Dropping unnecessary columns even when no row filter columns are present
    only_unnecessary = pl.DataFrame({"fiscal_year": ["Year 2009-2010"], "other": [42]})
    dropped = delete_invalid_rows_and_unecessary_columns(only_unnecessary)
    assert dropped.equals(pl.DataFrame({"other": [42]}))

    # Boundary positives kept; NaN, infinity, zero, blank strings, padded/lowercase cancellations, and nulls removed
    boundary = pl.DataFrame(
        {
            "invoice": [489434, 489435, 489436, 489437, 489438, 489439],
            "stock_code": ["85048", None, "85048", "85048", "85048", "85048"],
            "quantity": [1.0, 1.0, float("nan"), float("inf"), 1.0, 1.0],
            "price": [0.001, 1.0, 1.0, 1.0, float("nan"), float("inf")],
            "invoice_date": [dt, dt, dt, dt, dt, None],
        }
    )
    boundary_result = delete_invalid_rows_and_unecessary_columns(boundary)
    assert boundary_result["invoice"].to_list() == [489434]

    blank_and_padded = pl.DataFrame(
        {
            "invoice": ["", "   ", " C489449", "c489450", "489451", "489452"],
            "stock_code": ["85048", "85048", "85048", "85048", "   ", "85048"],
            "quantity": [1, 1, 1, 1, 1, 1],
            "price": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    blank_result = delete_invalid_rows_and_unecessary_columns(blank_and_padded)
    assert blank_result["invoice"].to_list() == ["489452"]

    # Empty DataFrame preserves schema minus unnecessary columns
    empty = boundary.head(0).with_columns(pl.lit("Year 2009-2010").alias("fiscal_year"))
    empty_result = delete_invalid_rows_and_unecessary_columns(empty)
    assert empty_result.height == 0
    assert "fiscal_year" not in empty_result.columns


def test_filter_administrative_products_removes_admin_and_preserves_valid_codes():
    df = pl.DataFrame(
        {
            "stock_code": [
                "85048",
                "85123A",
                "15056bl",
                "AD0001",
                "DCGS0003",
                "DCGS0058",
                "DCGSSGIRL",
                "SP1002",
                "POST",
                "DOT",
                "M",
                "m",
                "C2",
                "C3",
                "D",
                "S",
                "B",
                "BANK CHARGES",
                "BANKCHARGES",
                "AMAZONFEE",
                "AMAZON FEE",
                "CRUK",
                "PADS",
                "ADJUST",
                "ADJUST2",
                "TEST001",
                "TEST002",
                "GIFT",
                "gift_0001_10",
                "gift_0001_50",
                "22016",
                "23444",
                "23574",
                "23702",
            ]
        }
    )

    result = filter_administrative_products(df)

    assert result["stock_code"].to_list() == [
        "85048",
        "85123A",
        "15056bl",
        "AD0001",
        "DCGS0003",
        "DCGS0058",
        "DCGSSGIRL",
        "SP1002",
    ]


def test_filter_administrative_products_handles_edge_cases():
    # Missing stock_code and description columns leaves frame untouched
    no_relevant_cols = pl.DataFrame({"invoice": ["489434"]})
    assert filter_administrative_products(no_relevant_cols).equals(no_relevant_cols)

    # Empty DataFrame
    empty = pl.DataFrame({"stock_code": pl.Series([], dtype=pl.Utf8)})
    assert filter_administrative_products(empty).height == 0

    # All-null stock_code and description columns preserve nulls without crashing
    all_null = pl.DataFrame({"stock_code": [None, None], "description": [None, None]})
    assert filter_administrative_products(all_null).height == 2

    # Case-insensitivity, outer whitespace, null preservation, non-matching substrings, and operational descriptions
    edge_df = pl.DataFrame(
        {
            "stock_code": [
                " post ",
                "Gift",
                "adjust_note",
                "test",
                " 85048 ",
                "85048M",
                "MYTEST",
                "GIFTBOX",
                "PADLOCK",
                "AD1234",
                None,
                "85048",
                "85048",
                "85048",
                "85048",
            ],
            "description": [
                "POSTAGE",
                "Gift",
                "ADJUSTMENT",
                "TEST",
                "GLASS BALL",
                "MUG",
                "TEST TUBE",
                "GIFT BOX",
                "PADLOCK",
                "ADAPTER",
                None,
                "?",
                " damages ",
                "check",
                "sold as set on dotcom",
            ],
        }
    )
    result = filter_administrative_products(edge_df)
    assert result["stock_code"].to_list() == [
        " 85048 ",
        "85048M",
        "MYTEST",
        "GIFTBOX",
        "PADLOCK",
        "AD1234",
        None,
    ]


def test_deduplicate_rows_removes_exact_duplicates_preserving_first_order():
    df = pl.DataFrame(
        {
            "invoice": ["489435", "489434", "489435", "489436", "489434"],
            "stock_code": ["22041", "85048", "22041", "22042", "85048"],
            "quantity": [10, 12, 10, 5, 12],
        }
    )

    result = deduplicate_rows(df)

    assert result.to_dict(as_series=False) == {
        "invoice": ["489435", "489434", "489436"],
        "stock_code": ["22041", "85048", "22042"],
        "quantity": [10, 12, 5],
    }


def test_main_runs_full_preprocessing_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw = pl.DataFrame(
        {
            "Invoice": [
                " 489434 ",
                "489434",  # intra-sheet exact duplicate after trimming
                "536365",
                "536365",  # cross-sheet duplicate once fiscal_year is dropped
                "C489449",  # cancellation
                " c489450 ",  # padded lowercase cancellation
                "489436",  # zero price
                "489437",  # administrative POST
                "489438",  # administrative gift voucher
                "489441",  # 5-digit non-product carriage charge
                "489442",  # operational lowercase description with positive price
                "489439",  # valid non-5-digit product code DCGS0003, anonymous customer
                "489440",  # lowercase admin manual 'm'
                "489443",  # valid product starting with AD
            ],
            "StockCode": [
                " 85048 ",
                "85048",
                "22041",
                "22041",
                "85048",
                "85048",
                "22042",
                "POST",
                "gift_0001_20",
                "23444",
                "22043",
                "DCGS0003",
                "m",
                "AD0001",
            ],
            "Description": [
                "  GLASS BALL  ",
                "GLASS BALL",
                "FRAME ",
                "FRAME",
                "GLASS BALL",
                "GLASS BALL",
                "CUP",
                "POSTAGE",
                "Dotcomgiftshop Gift Voucher £20.00",
                "Next Day Carriage",
                "damages",
                "BOXED GLASS ASHTRAY",
                "Manual",
                "ADHESIVE HOOK",
            ],
            "Quantity": [12, 12, 6, 6, -1, 1, 5, 1, 1, 1, 1, 2, 1, 4],
            "InvoiceDate": [
                "12/01/2009 07:45",
                "12/01/2009 07:45",
                "12/01/2010 08:30",
                "12/01/2010 08:30",
                "12/01/2009 09:00",
                "12/01/2009 09:02",
                "12/01/2009 09:05",
                "12/01/2009 09:10",
                "12/01/2009 09:15",
                "12/01/2009 09:17",
                "12/01/2009 09:18",
                "12/01/2009 09:20",
                "12/01/2009 09:25",
                "12/01/2009 09:30",
            ],
            "Price": [6.95, 6.95, 2.10, 2.10, 6.95, 6.95, 0.0, 18.0, 20.0, 15.0, 1.5, 2.57, 2.55, 1.25],
            "Customer ID": [
                13085.0,
                13085.0,
                14000.0,
                14000.0,
                13085.0,
                13085.0,
                13085.0,
                13085.0,
                13085.0,
                13085.0,
                13085.0,
                None,
                13085.0,
                13085.0,
            ],
            "Country": [
                " United Kingdom ",
                "United Kingdom",
                "France ",
                "France",
                "UK",
                "UK",
                "UK",
                "UK",
                "UK",
                "UK",
                "UK",
                "UK",
                "UK",
                "UK",
            ],
            "fiscal_year": ["Year 2009-2010"] * 3 + ["Year 2010-2011"] + ["Year 2009-2010"] * 10,
        }
    )

    raw_parquet = tmp_path / "raw_transactions.parquet"
    raw.write_parquet(raw_parquet)
    real_load_data = load_data
    monkeypatch.setattr("retail_ranker.data.load_data", lambda data_path=raw_parquet: real_load_data(data_path))

    result = main()

    assert result.columns == [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
    ]
    assert result.height == 4
    assert result["invoice"].to_list() == ["489434", "536365", "489439", "489443"]
    assert result["stock_code"].to_list() == ["85048", "22041", "DCGS0003", "AD0001"]
    assert result["description"].to_list() == ["GLASS BALL", "FRAME", "BOXED GLASS ASHTRAY", "ADHESIVE HOOK"]
    assert result["country"].to_list() == ["United Kingdom", "France", "UK", "UK"]
    assert result["invoice_date"].dtype == pl.Datetime
    assert result["customer_id"].dtype == pl.Int64
    assert result["customer_id"].to_list() == [13085, 14000, None, 13085]
