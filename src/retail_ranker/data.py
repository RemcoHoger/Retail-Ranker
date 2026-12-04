"""Data processing utilities for the retail-ranker project.

This module contains functions for loading and preprocessing retail data from
a parquet file containing the Online Retail II dataset.

The pipeline:
 * Load the raw data from a parquet file.
 * Normalize column names to snake_case.
 * Clean whitespace and datatypes in object columns.
 * Delete invalid rows (e.g., missing invoice numbers, negative quantities).
 * Filter away "products" which are administrative.
 * Filter away duplicate rows.

dependencies:
    * polars (we won't use pandas because it is too slow for large datasets)
    * configs.configs.PathsConfig for configured data paths

Design choices:
  * Prices are filtered to be positive and higher than 0 to exclude administrative
    write-offs and unsolicited free samples so the ranker only learns from
    actual purchase intent.
  * Although customer ID can be NULL, we do not filter it out here yet because
    roughly 22% of the rows are transactions made by anonymous customers. This
    data is still usefull for downstream ranking tasks, so this is kept for now.
  * Administrative and non-product stock codes (including "POST", "DOT",
    "M"/"m", "C2", "C3", "D", "S", "B", "BANK CHARGES",
    "AMAZONFEE", "CRUK", "PADS", "ADJUST*", "TEST*", "GIFT",
    "gift_0001_*", and non-product 5-digit service/voucher SKUs "22016",
    "23444", "23574", "23702") plus lowercase/punctuation-only operational
    descriptions are filtered explicitly so valid non-5-digit product SKUs
    (such as "DCGS0003" and "SP1002") are retained.
  * ``deduplicate_rows`` runs after ``delete_invalid_rows_and_unecessary_columns``
    drops "fiscal_year" so both intra-sheet duplicates and cross-sheet
    Dec 1-9, 2010 overlap duplicates are removed deterministically.
"""

from collections.abc import Callable
from pathlib import Path
import re

import polars as pl

from configs.configs import PathsConfig
from retail_ranker.validation import validate_dataframe

INVOICE_DATE_FORMAT = "%m/%d/%Y %H:%M"
CANCELLATION_PREFIX = "C"
UNNECESSARY_COLUMNS = ("fiscal_year",)
REQUIRED_COLUMNS = ("invoice", "stock_code", "quantity", "price", "invoice_date")
ADMIN_STOCK_CODE_PATTERNS = (
    r"^ADJUST",
    r"^TEST",
    r"^POST$",
    r"^DOT$",
    r"^M$",
    r"^C[23]$",
    r"^D$",
    r"^S$",
    r"^B$",
    r"^BANK\s*CHARGES$",
    r"^AMAZON\s*FEE$",
    r"^CRUK$",
    r"^PADS$",
    r"^GIFT(?:_|$)",
    r"^22016$",  # Dotcomgiftshop Gift Voucher £100.00
    r"^23444$",  # Next Day Carriage
    r"^23574$",  # PACKING CHARGE
    r"^23702$",  # High Resolution Image
)
ADMIN_STOCK_CODE_REGEX = f"(?i)(?:{'|'.join(ADMIN_STOCK_CODE_PATTERNS)})"
ADMIN_DESCRIPTION_REGEX = r"^[a-z\s\?\*\.]+$"

COLUMN_NULL_DTYPES: dict[str, pl.DataType] = {
    "invoice": pl.Utf8,
    "description": pl.Utf8,
    "stock_code": pl.Utf8,
    "country": pl.Utf8,
    "customer_id": pl.Int64,
}

COLUMN_CLEANERS: dict[str, Callable[[pl.Expr], pl.Expr]] = {
    "invoice": lambda col: col.cast(pl.Utf8).str.strip_chars(),
    "description": lambda col: col.str.strip_chars(),
    "stock_code": lambda col: col.cast(pl.Utf8).str.strip_chars(),
    "country": lambda col: col.str.strip_chars(),
    "customer_id": lambda col: col.cast(pl.Int64),
}


def load_data(data_path: str | Path = PathsConfig.processed_parquet_path) -> pl.DataFrame:
    """Load the processed retail dataset from a Parquet file.

    Args:
        data_path: Path to the Parquet file. Defaults to
            PathsConfig.processed_parquet_path.

    Returns:
        A Polars DataFrame containing the loaded dataset.

    Raises:
        FileNotFoundError: If data_path does not exist or is not a file.
    """
    parquet_path = Path(data_path)
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet data file not found: {parquet_path}")

    return pl.read_parquet(parquet_path)


def normalize_column_names(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize column names to snake_case.

    Args:
        df: A Polars DataFrame with original column names.

    Returns:
        A Polars DataFrame with normalized column names.

    Raises:
        TypeError: If df is not a polars.DataFrame.
    """
    validate_dataframe(df)
    new_columns = [
        re.sub(r"\s+", "_", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", col.strip()).lower()) for col in df.columns
    ]
    return df.rename({old: new for old, new in zip(df.columns, new_columns)})


def _validate_customer_id_column(df: pl.DataFrame, col_dtype: pl.DataType) -> None:
    """Validate that a non-null ``customer_id`` column can be safely cast to Int64.

    Args:
        df: Source DataFrame containing a ``customer_id`` column.
        col_dtype: Polars dtype of the ``customer_id`` column.

    Raises:
        TypeError: If ``customer_id`` has Boolean dtype.
        ValueError: If a floating-point ``customer_id`` contains NaN, infinity,
            fractional values, or values outside the Int64 range.
    """
    if col_dtype == pl.Boolean:
        raise TypeError('Column "customer_id" cannot have Boolean dtype')
    if not col_dtype.is_float():
        return

    has_invalid_float = df.select(
        (
            pl.col("customer_id").is_not_null()
            & (~pl.col("customer_id").is_finite() | (pl.col("customer_id") != pl.col("customer_id").floor()))
        ).any()
    ).item()
    if has_invalid_float:
        raise ValueError('Column "customer_id" contains non-finite or fractional float values')

    try:
        df.select(pl.col("customer_id").cast(pl.Int64))
    except pl.exceptions.InvalidOperationError as exc:
        raise ValueError('Column "customer_id" contains values outside the Int64 range') from exc


def clean_object_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Clean whitespace and datatypes in object columns.

    Strips outer whitespace from "invoice", "description", "stock_code",
    and "country", casts "invoice" and "stock_code" (as well as all-null
    string columns) to Utf8, casts "customer_id" (including all-null columns)
    to Int64 without silent float truncation, and parses "invoice_date" only
    when it is stored as a string column.

    Args:
        df: A Polars DataFrame with normalized column names.

    Returns:
        A Polars DataFrame with cleaned object columns.

    Raises:
        TypeError: If df is not a polars.DataFrame or "customer_id" is Boolean.
        ValueError: If a floating-point "customer_id" column contains NaN,
            infinity, fractional non-integer values, or values outside Int64.
    """
    validate_dataframe(df)
    expressions: list[pl.Expr] = []
    for column, cleaner in COLUMN_CLEANERS.items():
        if column not in df.columns:
            continue
        col_dtype = df.schema[column]
        if col_dtype == pl.Null:
            expressions.append(pl.col(column).cast(COLUMN_NULL_DTYPES[column]).alias(column))
        else:
            if column == "customer_id":
                _validate_customer_id_column(df, col_dtype)
            expressions.append(cleaner(pl.col(column)).alias(column))

    if "invoice_date" in df.columns and df.schema["invoice_date"] == pl.String:
        expressions.append(
            pl.col("invoice_date")
            .str.strip_chars()
            .str.strptime(pl.Datetime, format=INVOICE_DATE_FORMAT)
            .alias("invoice_date")
        )
    return df.with_columns(expressions) if expressions else df


def delete_invalid_rows_and_unecessary_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Delete invalid rows and unnecessary columns.

    Drops configured unnecessary columns (such as "fiscal_year"), removes rows
    with missing or blank required fields, and filters out cancellations
    (invoices starting with "C" case-insensitively after trimming) as well
    as non-positive or non-finite quantities and prices.

    Args:
        df: A Polars DataFrame with retail transaction columns.

    Returns:
        A Polars DataFrame with invalid rows and unnecessary columns removed.

    Raises:
        TypeError: If df is not a polars.DataFrame.
    """
    validate_dataframe(df)
    columns_to_drop = [col for col in UNNECESSARY_COLUMNS if col in df.columns]
    if columns_to_drop:
        df = df.drop(columns_to_drop)

    conditions: list[pl.Expr] = [pl.col(col).is_not_null() for col in REQUIRED_COLUMNS if col in df.columns]
    if "invoice" in df.columns:
        invoice_norm = pl.col("invoice").cast(pl.Utf8).str.strip_chars()
        conditions.append(
            (invoice_norm.str.len_chars() > 0) & (~invoice_norm.str.to_uppercase().str.starts_with(CANCELLATION_PREFIX))
        )
    if "stock_code" in df.columns:
        conditions.append(pl.col("stock_code").cast(pl.Utf8).str.strip_chars().str.len_chars() > 0)
    if "quantity" in df.columns:
        conditions.append((pl.col("quantity") > 0) & pl.col("quantity").is_finite())
    if "price" in df.columns:
        conditions.append((pl.col("price") > 0) & pl.col("price").is_finite())

    if not conditions:
        return df

    combined_filter = conditions[0]
    for condition in conditions[1:]:
        combined_filter = combined_filter & condition
    return df.filter(combined_filter)


def filter_administrative_products(df: pl.DataFrame) -> pl.DataFrame:
    """Filter out administrative and non-product rows.

    Removes rows whose "stock_code" matches known administrative or
    non-product entries defined in ADMIN_STOCK_CODE_PATTERNS (such as
    "ADJUST*", "TEST*", "POST", "DOT", "M", "C2", "C3", "D",
    "S", "B", "BANK CHARGES", "AMAZONFEE", "CRUK", "PADS",
    "GIFT", "gift_0001_*", and non-product service/voucher codes
    "22016", "23444", "23574", "23702") case-insensitively while
    preserving valid non-5-digit product codes such as "DCGS0003" and
    "SP1002". When a string "description" column is present, also removes
    lowercase/punctuation-only warehouse notes matching
    ADMIN_DESCRIPTION_REGEX.

    Args:
        df: A Polars DataFrame with retail transaction columns.

    Returns:
        A Polars DataFrame with administrative products filtered out.

    Raises:
        TypeError: If df is not a polars.DataFrame.
    """
    validate_dataframe(df)
    is_admin_checks: list[pl.Expr] = []

    if "stock_code" in df.columns and df.schema["stock_code"] != pl.Null:
        # fill_null(False) prevents Polars three-valued logic from silently dropping null stock codes here.
        is_admin_checks.append(
            pl.col("stock_code").str.strip_chars().str.contains(ADMIN_STOCK_CODE_REGEX).fill_null(False)
        )

    if "description" in df.columns and df.schema["description"] != pl.Null:
        is_admin_checks.append(
            pl.col("description").str.strip_chars().str.contains(ADMIN_DESCRIPTION_REGEX).fill_null(False)
        )

    if not is_admin_checks:
        return df

    is_admin = is_admin_checks[0]
    for check in is_admin_checks[1:]:
        is_admin = is_admin | check
    return df.filter(~is_admin)


def deduplicate_rows(df: pl.DataFrame) -> pl.DataFrame:
    """Remove exact duplicate rows from the DataFrame.

    Keeps the first occurrence of each distinct row and preserves original row
    ordering deterministically.

    Args:
        df: A Polars DataFrame with retail transaction columns.

    Returns:
        A Polars DataFrame with duplicate rows removed.

    Raises:
        TypeError: If df is not a polars.DataFrame.
    """
    validate_dataframe(df)
    return df.unique(subset=None, keep="first", maintain_order=True)


def main() -> pl.DataFrame:
    """Run the full retail data loading and preprocessing pipeline.

    Returns:
        A cleaned, deduplicated Polars DataFrame ready for downstream tasks.
    """
    df = load_data()
    df = normalize_column_names(df)
    df = clean_object_columns(df)
    df = delete_invalid_rows_and_unecessary_columns(df)
    df = filter_administrative_products(df)
    return deduplicate_rows(df)


if __name__ == "__main__":  # pragma: no cover
    main()
