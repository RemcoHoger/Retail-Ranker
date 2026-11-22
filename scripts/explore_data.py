"""Quick exploratory data analysis script for "data/processed/data.parquet".

Summarizes schema, nulls, duplicates, invalid/negative values, cancellations,
non-product stock codes, and whitespace/formatting anomalies to inform data
cleaning and filtering rules.

Dependencies:
    - polars for fast DataFrame inspection.
    - ``retail_ranker.data.load_data`` to read the configured Parquet dataset.
"""

import polars as pl

from retail_ranker.data import load_data


def summarize_dataset(df: pl.DataFrame) -> None:
    """Print key data quality and filtering diagnostics for the retail dataset.

    Args:
        df: Loaded retail transactions DataFrame.
    """
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\n--- Schema ---")
    for name, dtype in df.schema.items():
        print(f"  {name}: {dtype}")

    print("\n--- Null Counts ---")
    null_counts = df.null_count().to_dicts()[0]
    for col, count in null_counts.items():
        pct = (count / df.height) * 100 if df.height else 0.0
        print(f"  {col}: {count:,} ({pct:.2f}%)")

    duplicate_count = df.height - df.unique().height
    print(f"\n--- Exact Duplicate Rows ---\n  {duplicate_count:,}")

    print("\n--- Fiscal Year & Date Range ---")
    print(df.group_by("fiscal_year").len().sort("fiscal_year"))
    print(df.select(pl.min("InvoiceDate").alias("min_date"), pl.max("InvoiceDate").alias("max_date")))

    print("\n--- Quantity & Price Anomalies ---")
    anomalies = df.select(
        (pl.col("Quantity") <= 0).sum().alias("qty_le_0"),
        (pl.col("Quantity") < 0).sum().alias("qty_lt_0"),
        (pl.col("Price") < 0).sum().alias("price_lt_0"),
        (pl.col("Price") == 0).sum().alias("price_eq_0"),
        pl.col("Invoice").str.starts_with("C").sum().alias("invoice_starts_C"),
        (~pl.col("Invoice").str.contains(r"^\d{6}$")).sum().alias("invoice_not_6_digits"),
    )
    print(anomalies)

    print("\n--- Non-Standard StockCodes (not 5 digits + optional letters) ---")
    non_standard_codes = (
        df.filter(~pl.col("StockCode").str.contains(r"^\d{5}[A-Za-z]*$"))
        .group_by("StockCode", "Description")
        .len()
        .sort("len", descending=True)
        .head(25)
    )
    print(non_standard_codes)

    print("\n--- Description Whitespace & Lowercase Checks ---")
    desc_checks = df.select(
        (pl.col("Description") != pl.col("Description").str.strip_chars()).sum().alias("has_outer_whitespace"),
        pl.col("Description").str.contains(r"^[a-z\s\?\*\.]+$").sum().alias("lowercase_or_punct_only"),
    )
    print(desc_checks)

    print("\n--- Top/Unusual Countries ---")
    print(f"  Unique countries: {df['Country'].n_unique()}")
    print(df.filter(pl.col("Country") == "Unspecified").select(pl.len().alias("unspecified_country_rows")))


def main() -> None:
    """Load the processed Parquet dataset and print data exploration diagnostics."""
    df = load_data()
    summarize_dataset(df)


if __name__ == "__main__":
    main()
