"""Unmocked integration test from multi-sheet ``.xlsx`` workbook to ranking features.

Verifies the real contract boundary across:
    ``openpyxl`` 2-sheet Excel workbook -> ``scripts.xlsx_to_parquet.convert_xlsx_to_parquet``
    -> ``retail_ranker.data`` -> ``retail_ranker.features`` -> ``validate_ranking_dataframe``.
"""

from datetime import datetime
from pathlib import Path

import openpyxl
import polars as pl

from retail_ranker.data import (
    clean_object_columns,
    deduplicate_rows,
    delete_invalid_rows_and_unecessary_columns,
    filter_administrative_products,
    load_data,
    normalize_column_names,
)
from retail_ranker.features import (
    GLOBAL_COUNTRY_KEY,
    RANKING_DATASET_SCHEMA,
    main as run_feature_pipeline,
)
from retail_ranker.validation import validate_ranking_dataframe
from scripts.xlsx_to_parquet import convert_xlsx_to_parquet

HEADERS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]


def _create_two_sheet_retail_workbook(xlsx_path: Path) -> Path:
    """Write a real 2-sheet Online Retail II-shaped Excel workbook via ``openpyxl``."""
    workbook = openpyxl.Workbook()

    sheet_1 = workbook.active
    assert sheet_1 is not None
    sheet_1.title = "Year 2009-2010"
    sheet_1.append(HEADERS)
    sheet_1_rows = [
        [
            489434,
            85048,
            " 15CM CHRISTMAS GLASS BALL ",
            2,
            datetime(2010, 1, 10, 9, 0),
            6.95,
            13085.0,
            " United Kingdom ",
        ],
        [489434, "85123A", "WHITE HANGING HEART", 1, datetime(2010, 1, 10, 9, 0), 2.55, 13085.0, "United Kingdom"],
        [489435, "DCGS0003", "BOXED GLASS ASHTRAY", 3, datetime(2010, 3, 14, 11, 15), 2.46, 13085.0, "United Kingdom"],
        [489436, 22041, "RECORD FRAME 7", 2, datetime(2010, 5, 20, 14, 30), 2.10, 14000.0, "France"],
        [489437, "SP1002", "KID'S CHALKBOARD", 4, datetime(2010, 7, 1, 10, 0), 2.95, 14000.0, "France"],
        [489438, 85048, "15CM CHRISTMAS GLASS BALL", 5, datetime(2010, 8, 5, 12, 0), 6.95, None, "United Kingdom"],
        [
            "C489439",
            85048,
            "15CM CHRISTMAS GLASS BALL",
            -2,
            datetime(2010, 8, 6, 12, 0),
            6.95,
            13085.0,
            "United Kingdom",
        ],
        [489440, "POST", "POSTAGE", 1, datetime(2010, 8, 7, 12, 0), 18.00, 13085.0, "United Kingdom"],
        [
            489441,
            "22016",
            "DOTCOMGIFTSHOP GIFT VOUCHER",
            1,
            datetime(2010, 8, 8, 12, 0),
            100.00,
            13085.0,
            "United Kingdom",
        ],
        [489442, 85048, "damaged stock...", 1, datetime(2010, 8, 9, 12, 0), 6.95, 13085.0, "United Kingdom"],
        # Cross-sheet Dec 1-9, 2010 overlap row duplicated identically in sheet 2.
        [536365, "85123A", "WHITE HANGING HEART", 6, datetime(2010, 12, 1, 8, 26), 2.55, 13085.0, "United Kingdom"],
    ]
    for row in sheet_1_rows:
        sheet_1.append(row)

    sheet_2 = workbook.create_sheet(title="Year 2010-2011")
    sheet_2.append(HEADERS)
    sheet_2_rows = [
        # Exact overlap row from Dec 1, 2010 (different fiscal_year before dropping).
        [536365, "85123A", "WHITE HANGING HEART", 6, datetime(2010, 12, 1, 8, 26), 2.55, 13085.0, "United Kingdom"],
        [536366, 22041, "RECORD FRAME 7", 2, datetime(2011, 2, 18, 10, 0), 2.10, 13085.0, "United Kingdom"],
        [536367, "SP1002", "KID'S CHALKBOARD", 1, datetime(2011, 4, 22, 15, 45), 2.95, 15000.0, "France"],
        [536368, 85048, "15CM CHRISTMAS GLASS BALL", 0, datetime(2011, 4, 23, 9, 0), 6.95, 15000.0, "France"],
    ]
    for row in sheet_2_rows:
        sheet_2.append(row)

    workbook.save(xlsx_path)
    return xlsx_path


def test_unmocked_xlsx_workbook_through_parquet_cleaning_and_features(tmp_path: Path) -> None:
    xlsx_path = _create_two_sheet_retail_workbook(tmp_path / "online_retail_II.xlsx")
    processed_dir = tmp_path / "processed"

    parquet_path = convert_xlsx_to_parquet(xlsx_path, processed_dir)
    assert parquet_path.is_file()

    raw_df = load_data(parquet_path)
    assert set(raw_df["fiscal_year"].to_list()) == {"Year 2009-2010", "Year 2010-2011"}
    assert raw_df.height == 15

    # Full unmocked retail_ranker.data cleaning pipeline.
    cleaned_df = normalize_column_names(raw_df)
    cleaned_df = clean_object_columns(cleaned_df)
    cleaned_df = delete_invalid_rows_and_unecessary_columns(cleaned_df)
    cleaned_df = filter_administrative_products(cleaned_df)
    cleaned_df = deduplicate_rows(cleaned_df)

    # 15 raw rows - 1 cancellation - 2 admin SKUs (POST, 22016) - 1 lowercase note - 1 zero qty - 1 cross-sheet dup = 9.
    assert "fiscal_year" not in cleaned_df.columns
    assert cleaned_df.height == 9
    assert cleaned_df.schema["customer_id"] == pl.Int64
    assert cleaned_df.schema["stock_code"] == pl.Utf8
    assert isinstance(cleaned_df.schema["invoice_date"], pl.Datetime)
    assert {"85048", "85123A", "DCGS0003", "22041", "SP1002"} == set(cleaned_df["stock_code"].to_list())
    assert cleaned_df.filter(pl.col("invoice") == "536365").height == 1

    # Full unmocked retail_ranker.features pipeline.
    feature_outputs = run_feature_pipeline(
        df=cleaned_df,
        train_fraction=0.75,
        max_history_len=4,
        num_negatives=2,
        seed=42,
    )

    train_ranking = feature_outputs["train_ranking"]
    test_ranking = feature_outputs["test_ranking"]
    assert train_ranking.schema == RANKING_DATASET_SCHEMA
    assert test_ranking.schema == RANKING_DATASET_SCHEMA
    validate_ranking_dataframe(train_ranking, "xlsx train integration")
    validate_ranking_dataframe(test_ranking, "xlsx test integration")

    mappings = feature_outputs["mappings"]
    assert set(mappings["country_to_idx"].keys()) == {"France", "United Kingdom"}
    assert len(mappings["item_to_idx"]) == 5

    popularity_df = feature_outputs["popularity"]
    assert GLOBAL_COUNTRY_KEY in set(popularity_df["country"].to_list())

    histories_df = feature_outputs["customer_histories"]
    assert histories_df.schema == {"customer_id": pl.Int64, "history_item_indices": pl.List(pl.Int64)}
    assert set(histories_df["customer_id"].to_list()) == {13085, 14000, 15000}
