"""Feature engineering and dataset construction for the retail-ranker project.

This module transforms cleaned transaction data from retail_ranker.data into
leakage-free training/evaluation datasets and serving artifacts for both the
Popularity Baseline and the Deep & Cross Network (DCN) candidate ranker.

The pipeline:
 * Perform a strict chronological train/test split on "invoice_date" while
   preserving invoice-level integrity.
 * Compute a per-country (and global fallback) Popularity Baseline on the full
   training set, including anonymous guest transactions.
 * Fit deterministic integer ID mappings (item_to_idx, country_to_idx)
   strictly on the training set, reserving index 0 for "<PAD>/<UNK>".
 * Construct point-in-time customer purchase histories (representation learning)
   for training/evaluation, plus latest per-customer histories for online serving.
 * Generate explicit positive/negative candidate-ranking examples for Binary
   Cross-Entropy (BCE) training with contextual features (country, month).

Dependencies:
 * polars (fast multi-core dataframe transformations)
 * retail_ranker.data (cleaned transaction input)
 * configs.configs.run_config (default random seed configuration)

Design choices:
 * Chronological splitting via an invoice-level cutoff timestamp (the earliest
   "invoice_date" per "invoice") prevents temporal data leakage and guarantees
   that all line items belonging to a single invoice stay in the same split,
   even when checkout spans a minute boundary.
 * Popularity is measured by unique order count (``invoice.n_unique()``) rather
   than summed "quantity" so bulk wholesale orders do not skew item rankings.
   Anonymous transactions ("customer_id" is null) are retained here because
   they represent ~22% of valid demand and improve cold-start recommendations.
 * Purchase histories are built strictly from orders prior to the current
   invoice to prevent target leakage, capped at max_history_len most recent
   items, and padded with [0] for first-time customers so PyTorch mean
   pooling operates without empty-sequence errors.
 * Because Online Retail II contains purchase logs without impression/click logs,
   explicit negatives are sampled uniformly from in-catalog items not present in
   the customer's current basket using a fixed RNG seed for reproducibility.
"""

import json
from pathlib import Path
import random
from typing import Any

import polars as pl

from configs.configs import run_config
from retail_ranker.data import main as load_cleaned_data

DEFAULT_TRAIN_FRACTION = 0.8
DEFAULT_MAX_HISTORY_LEN = 50
DEFAULT_NUM_NEGATIVES = 4
DEFAULT_RANDOM_SEED = run_config.default_random_seed
PAD_UNK_IDX = 0
INT64_MAX = (1 << 63) - 1
GLOBAL_COUNTRY_KEY = "__GLOBAL__"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0

POPULARITY_ARTIFACT_FILENAME = "popularity.parquet"
MAPPINGS_ARTIFACT_FILENAME = "mappings.json"
CUSTOMER_HISTORIES_ARTIFACT_FILENAME = "customer_histories.parquet"

SPLIT_REQUIRED_COLUMNS = frozenset({"invoice_date", "invoice"})
POPULARITY_REQUIRED_COLUMNS = frozenset({"country", "stock_code", "invoice"})
MAPPING_REQUIRED_COLUMNS = frozenset({"stock_code", "country"})
HISTORY_REQUIRED_COLUMNS = frozenset({"customer_id", "invoice", "invoice_date", "country", "stock_code"})
RANKING_REQUIRED_COLUMNS = frozenset({"customer_id", "invoice_date", "country", "basket_items", "history_item_indices"})

RANKING_DATASET_SCHEMA: dict[str, pl.DataType] = {
    "customer_id": pl.Int64,
    "country_idx": pl.Int64,
    "month": pl.Int8,
    "history_item_indices": pl.List(pl.Int64),
    "candidate_item_idx": pl.Int64,
    "label": pl.Int8,
}


def _validate_dataframe(df: pl.DataFrame, required_columns: frozenset[str], context: str) -> None:
    """Ensure df is an eager Polars DataFrame containing all required columns.

    Args:
        df: Candidate DataFrame object to validate.
        required_columns: Column names required for the downstream operation.
        context: Short operation name included in error messages.

    Raises:
        TypeError: If df is not a polars.DataFrame.
        ValueError: If any column in required_columns is absent from df.
    """
    if not isinstance(df, pl.DataFrame):
        raise TypeError(f"Expected a polars.DataFrame for {context}, got {type(df)}")

    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns for {context}: {missing_columns}")


def _validate_non_null_columns(df: pl.DataFrame, columns: tuple[str, ...], context: str) -> None:
    """Ensure specified columns in df contain no null values.

    Args:
        df: Polars DataFrame to inspect.
        columns: Ordered column names that must not contain nulls.
        context: Short operation name included in error messages.

    Raises:
        ValueError: If any column in columns has one or more null values.
    """
    for column in columns:
        if df[column].null_count() > 0:
            raise ValueError(f'Column "{column}" contains null values for {context}')


def _validate_temporal_column(df: pl.DataFrame, column: str, context: str) -> None:
    """Ensure a column has a Polars Date or Datetime dtype.

    Args:
        df: Polars DataFrame to inspect.
        column: Column name expected to hold calendar dates or timestamps.
        context: Short operation name included in error messages.

    Raises:
        TypeError: If df.schema[column] is neither pl.Date nor pl.Datetime.
    """
    dtype = df.schema[column]
    if not isinstance(dtype, (pl.Date, pl.Datetime)):
        raise TypeError(f'Column "{column}" must have a Date or Datetime dtype for {context}, got {dtype}')


def _validate_int_list_columns(df: pl.DataFrame, columns: tuple[str, ...], context: str) -> None:
    """Ensure specified columns have Polars List dtypes with integer elements.

    Args:
        df: Polars DataFrame to inspect.
        columns: Ordered column names expected to hold integer index lists.
        context: Short operation name included in error messages.

    Raises:
        TypeError: If any column is not a pl.List with an integer inner dtype.
    """
    for column in columns:
        dtype = df.schema[column]
        if not isinstance(dtype, pl.List) or not dtype.inner.is_integer():
            raise TypeError(f'Column "{column}" must have a List of integer dtype for {context}, got {dtype}')


def _validate_train_fraction(train_fraction: float) -> None:
    """Ensure train_fraction is a real number strictly in (0, 1).

    Args:
        train_fraction: Fraction of the timeline allocated to training.

    Raises:
        TypeError: If train_fraction is a bool or not an int/float.
        ValueError: If train_fraction is not strictly between 0 and 1.
    """
    if isinstance(train_fraction, bool) or not isinstance(train_fraction, (int, float)):
        raise TypeError(f"train_fraction must be a float, got {type(train_fraction)}")
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")


def _validate_positive_int(value: int, name: str) -> None:
    """Ensure a configuration parameter is a strictly positive integer.

    Args:
        value: Candidate integer parameter value.
        name: Parameter name included in error messages.

    Raises:
        TypeError: If value is a bool or not an int.
        ValueError: If value is less than 1.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value)}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def _validate_int(value: int, name: str) -> None:
    """Ensure a parameter is an int (excluding bool).

    Args:
        value: Candidate integer parameter value.
        name: Parameter name included in error messages.

    Raises:
        TypeError: If value is a bool or not an int.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value)}")


def _validate_mapping(mapping: dict[str, int], name: str) -> None:
    """Ensure an ID lookup table maps strings to strictly positive Int64 integers.

    Args:
        mapping: Candidate mapping object.
        name: Parameter name included in error messages.

    Raises:
        TypeError: If mapping is not a dict, any key is not a str, or any
            value is a bool or not an int.
        ValueError: If any mapped index is <= PAD_UNK_IDX (0) or > INT64_MAX.
    """
    if not isinstance(mapping, dict):
        raise TypeError(f"Expected {name} to be a dict, got {type(mapping)}")

    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"Keys in {name} must be str, got {type(key)}")
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Values in {name} must be int, got {type(value)} for key {key!r}")
        if value <= PAD_UNK_IDX:
            raise ValueError(f"Values in {name} must be > {PAD_UNK_IDX} (reserved for padding/unk), got {value}")
        if value > INT64_MAX:
            raise ValueError(f"Values in {name} must be <= {INT64_MAX} (Int64 max), got {value}")


def _validate_artifacts_dir(artifacts_dir: str | Path) -> Path:
    """Validate an artifact output directory path and return it as a pathlib.Path.

    Args:
        artifacts_dir: Candidate output directory path.

    Returns:
        Validated pathlib.Path object.

    Raises:
        TypeError: If artifacts_dir is neither a str nor a pathlib.Path.
        ValueError: If artifacts_dir is empty or whitespace-only.
        NotADirectoryError: If artifacts_dir exists and is not a directory.
    """
    if not isinstance(artifacts_dir, (str, Path)):
        raise TypeError(f"artifacts_dir must be a str or Path, got {type(artifacts_dir)}")
    if not str(artifacts_dir).strip():
        raise ValueError("artifacts_dir cannot be empty or whitespace")

    output_dir = Path(artifacts_dir)
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"artifacts_dir exists and is not a directory: {output_dir}")

    return output_dir


def temporal_train_test_split(
    df: pl.DataFrame,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split cleaned transactions chronologically without data leakage.

    Computes each invoice's canonical timestamp as its earliest "invoice_date",
    takes the train_fraction quantile of those invoice timestamps as the cutoff,
    and assigns all rows whose invoice starts strictly before the cutoff to the
    training set and all remaining rows to the test set. Splitting on the
    invoice-level timestamp guarantees that every line item of a single invoice
    stays in the same split even when checkout spans multiple timestamps.
    Retains rows where "customer_id" is null.

    Args:
        df: Cleaned Polars DataFrame produced by retail_ranker.data.
            Must contain "invoice_date" and "invoice".
        train_fraction: Fraction of the timeline allocated to training.
            Must satisfy 0.0 < train_fraction < 1.0.

    Returns:
        A tuple (train_df, test_df) of Polars DataFrames.

    Raises:
        TypeError: If df is not a polars.DataFrame, train_fraction is not a
            real number, or "invoice_date" does not have a Date/Datetime dtype.
        ValueError: If train_fraction is not in (0, 1), df is empty, required
            columns are missing, or "invoice" / "invoice_date" contain nulls.
    """
    _validate_dataframe(df, SPLIT_REQUIRED_COLUMNS, "train/test split")
    _validate_train_fraction(train_fraction)
    if df.is_empty():
        raise ValueError("Input DataFrame is empty; cannot perform train/test split")
    _validate_temporal_column(df, "invoice_date", "train/test split")
    _validate_non_null_columns(df, ("invoice", "invoice_date"), "train/test split")

    # Using per-invoice min timestamp keeps multi-timestamp invoices intact across the cutoff.
    invoice_start = pl.col("invoice_date").min().over("invoice")
    cutoff_timestamp = df.select(invoice_start.quantile(train_fraction)).item()
    train_df = df.filter(invoice_start < cutoff_timestamp)
    test_df = df.filter(invoice_start >= cutoff_timestamp)

    return train_df, test_df


def _compute_popularity_scores(df: pl.DataFrame) -> pl.DataFrame:
    """Count unique invoices per ("country", "stock_code") and normalize per country.

    Args:
        df: Polars DataFrame containing "country", "stock_code", and "invoice".

    Returns:
        A Polars DataFrame with schema:
            - "country" (Utf8)
            - "stock_code" (Utf8)
            - "popularity_score" (Float64)
    """
    return (
        df.group_by(["country", "stock_code"])
        .agg(pl.col("invoice").n_unique().alias("order_count"))
        .with_columns((pl.col("order_count") / pl.col("order_count").max().over("country")).alias("popularity_score"))
        .select(["country", "stock_code", "popularity_score"])
    )


def build_popularity_baseline(train_df: pl.DataFrame) -> pl.DataFrame:
    """Compute normalized item popularity scores per country and globally.

    Uses all rows in train_df to count unique orders ("invoice") per
    ("country", "stock_code"). Scores are normalized to (0, 1] within each
    non-null country by dividing by that country's maximum order count. Also
    appends a GLOBAL_COUNTRY_KEY ("__GLOBAL__") fallback aggregated across all
    rows (including rows with null "country") for unseen countries or
    "Unspecified". Output rows are sorted deterministically by "country"
    ascending, "popularity_score" descending, and "stock_code" ascending.

    Args:
        train_df: Chronological training DataFrame containing "country",
            "stock_code", and "invoice".

    Returns:
        A deterministically ordered Polars DataFrame with schema:
            - "country" (Utf8)
            - "stock_code" (Utf8)
            - "popularity_score" (Float64)

    Raises:
        TypeError: If train_df is not a polars.DataFrame.
        ValueError: If required columns are missing, train_df is empty,
            "stock_code" / "invoice" contain null values, or "country"
            contains the reserved GLOBAL_COUNTRY_KEY ("__GLOBAL__").
    """
    _validate_dataframe(train_df, POPULARITY_REQUIRED_COLUMNS, "popularity baseline")
    if train_df.is_empty():
        raise ValueError("Input training DataFrame is empty; cannot compute popularity baseline")
    _validate_non_null_columns(train_df, ("stock_code", "invoice"), "popularity baseline")

    normalized_df = train_df.with_columns(
        pl.col("country").cast(pl.Utf8),
        pl.col("stock_code").cast(pl.Utf8),
    )
    if (normalized_df["country"] == GLOBAL_COUNTRY_KEY).any():
        raise ValueError(f'Column "country" cannot contain reserved key "{GLOBAL_COUNTRY_KEY}" for popularity baseline')
    country_scores = _compute_popularity_scores(normalized_df.filter(pl.col("country").is_not_null()))
    global_scores = _compute_popularity_scores(normalized_df.with_columns(pl.lit(GLOBAL_COUNTRY_KEY).alias("country")))

    return pl.concat([country_scores, global_scores], how="vertical").sort(
        ["country", "popularity_score", "stock_code"],
        descending=[False, True, False],
    )


def _build_token_mapping(df: pl.DataFrame, column: str) -> dict[str, int]:
    """Map sorted unique non-null string tokens in column to 1-based indices.

    Args:
        df: Source Polars DataFrame.
        column: Column name whose unique non-null values are indexed.

    Returns:
        Deterministic dictionary mapping each string token to an integer >= 1.
    """
    unique_tokens = sorted(df.select(pl.col(column).cast(pl.Utf8)).drop_nulls().unique().to_series().to_list())
    return {token: idx for idx, token in enumerate(unique_tokens, start=1)}


def build_id_mappings(train_df: pl.DataFrame) -> dict[str, dict[str, int]]:
    """Build deterministic string-to-integer ID mappings from training data.

    Fits item_to_idx on sorted unique non-null "stock_code" values (mapped to
    1..N) and country_to_idx on sorted unique non-null "country" values
    (mapped to 1..M). Index 0 (PAD_UNK_IDX) is strictly reserved
    for padding and unseen items/countries during evaluation and online serving.

    Args:
        train_df: Chronological training DataFrame containing "stock_code"
            and "country".

    Returns:
        A dictionary with keys "item_to_idx" and "country_to_idx",
        each mapping string tokens to positive integer indices (>= 1).

    Raises:
        TypeError: If train_df is not a polars.DataFrame.
        ValueError: If required columns are missing or train_df is empty.
    """
    _validate_dataframe(train_df, MAPPING_REQUIRED_COLUMNS, "ID mappings")
    if train_df.is_empty():
        raise ValueError("Input training DataFrame is empty; cannot build ID mappings")

    return {
        "item_to_idx": _build_token_mapping(train_df, "stock_code"),
        "country_to_idx": _build_token_mapping(train_df, "country"),
    }


def _empty_customer_histories(invoice_date_dtype: pl.DataType) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Create empty typed customer-history DataFrames when no known customers exist.

    Args:
        invoice_date_dtype: Polars dtype of the input "invoice_date" column.

    Returns:
        A tuple (empty_invoice_histories, empty_latest_histories) with the
        exact schemas produced by ``build_customer_histories``.
    """
    empty_invoice_histories = pl.DataFrame(
        schema={
            "customer_id": pl.Int64,
            "invoice": pl.Utf8,
            "invoice_date": invoice_date_dtype,
            "country": pl.Utf8,
            "basket_items": pl.List(pl.Int64),
            "history_item_indices": pl.List(pl.Int64),
        }
    )
    empty_latest_histories = pl.DataFrame(
        schema={
            "customer_id": pl.Int64,
            "history_item_indices": pl.List(pl.Int64),
        }
    )
    return empty_invoice_histories, empty_latest_histories


def _cast_customer_id_int64(df: pl.DataFrame) -> pl.DataFrame:
    """Validate and cast non-null "customer_id" values to Int64 without silent truncation.

    Args:
        df: Non-empty transaction DataFrame with non-null "customer_id".

    Returns:
        Polars DataFrame with "customer_id" cast to Int64.

    Raises:
        TypeError: If "customer_id" does not have an integer or float dtype.
        ValueError: If a floating-point "customer_id" contains NaN, infinity,
            or non-integer fractional values, or if any value overflows Int64.
    """
    dtype = df.schema["customer_id"]
    if not (dtype.is_integer() or dtype.is_float()):
        raise TypeError(f'Column "customer_id" must have an integer or float dtype for customer histories, got {dtype}')

    if dtype.is_float():
        is_whole = df.select(
            (pl.col("customer_id").is_finite() & (pl.col("customer_id") == pl.col("customer_id").floor())).all()
        ).item()
        if not is_whole:
            raise ValueError('Column "customer_id" contains non-finite or fractional float values')

    try:
        return df.with_columns(pl.col("customer_id").cast(pl.Int64))
    except pl.exceptions.InvalidOperationError as exc:
        raise ValueError('Column "customer_id" contains values outside the Int64 range') from exc


def _aggregate_invoice_baskets(df: pl.DataFrame, item_to_idx: dict[str, int]) -> pl.DataFrame:
    """Encode stock codes and aggregate transactions into chronological invoice baskets.

    Normalizes string columns to Utf8, casts "customer_id" to Int64, maps
    "stock_code" via item_to_idx (defaulting unseen or null codes to
    PAD_UNK_IDX), collapses line items into unique per-invoice baskets, and
    sorts by ("customer_id", "invoice_date", "invoice").

    Args:
        df: Non-empty transaction DataFrame with non-null "customer_id",
            "invoice", and "invoice_date".
        item_to_idx: Mapping from "stock_code" to integer index (1..N).

    Returns:
        A chronologically sorted invoice-level Polars DataFrame with columns
        "customer_id", "invoice", "invoice_date", "country", and "basket_items".
    """
    normalized_df = _cast_customer_id_int64(df).with_columns(
        pl.col("invoice").cast(pl.Utf8),
        pl.col("country").cast(pl.Utf8),
        pl.col("stock_code")
        .cast(pl.Utf8)
        .replace_strict(item_to_idx, default=PAD_UNK_IDX, return_dtype=pl.Int64)
        .alias("item_idx"),
    )

    return (
        normalized_df.group_by(["customer_id", "invoice"])
        .agg(
            pl.col("invoice_date").min().alias("invoice_date"),
            pl.col("country").first().alias("country"),
            pl.col("item_idx").unique(maintain_order=True).alias("basket_items"),
        )
        .sort(["customer_id", "invoice_date", "invoice"])
    )


def _accumulate_customer_histories(
    invoices_df: pl.DataFrame,
    max_history_len: int,
) -> tuple[list[list[int]], list[int], list[list[int]]]:
    """Compute strictly point-in-time and latest purchase histories per customer.

    Walks chronologically sorted invoice baskets per customer so each invoice
    receives only items purchased in strictly earlier invoices (or [PAD_UNK_IDX]
    for a customer's first invoice), capped to the most recent max_history_len
    items.

    Args:
        invoices_df: Invoice-level Polars DataFrame sorted by
            ("customer_id", "invoice_date", "invoice") containing "customer_id"
            and "basket_items".
        max_history_len: Maximum number of historical item indices to retain.

    Returns:
        A tuple (point_in_time_histories, latest_customer_ids, latest_histories)
        aligned with invoices_df rows and unique customers respectively.
    """
    point_in_time_histories: list[list[int]] = []
    latest_customer_ids: list[int] = []
    latest_histories: list[list[int]] = []

    current_customer: int | None = None
    running_history: list[int] = []

    for customer_id, basket_items in invoices_df.select(["customer_id", "basket_items"]).iter_rows():
        if customer_id != current_customer:
            if current_customer is not None:
                latest_customer_ids.append(current_customer)
                latest_histories.append(running_history[-max_history_len:])
            current_customer = customer_id
            running_history = []

        # Slicing creates a fresh list so subsequent extends do not mutate earlier snapshots.
        if running_history:
            point_in_time_histories.append(running_history[-max_history_len:])
        else:
            point_in_time_histories.append([PAD_UNK_IDX])

        running_history.extend(basket_items)
        if len(running_history) > max_history_len:
            running_history = running_history[-max_history_len:]

    if current_customer is not None:
        latest_customer_ids.append(current_customer)
        latest_histories.append(running_history[-max_history_len:])

    return point_in_time_histories, latest_customer_ids, latest_histories


def build_customer_histories(
    df: pl.DataFrame,
    item_to_idx: dict[str, int],
    max_history_len: int = DEFAULT_MAX_HISTORY_LEN,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Construct point-in-time and latest customer purchase histories.

    Filters out rows with null "customer_id", maps "stock_code" to integer
    indices using item_to_idx (defaulting unseen or null codes to PAD_UNK_IDX),
    and aggregates transactions to invoice-level baskets.

    For each customer's chronologically ordered invoices:
      * invoice_histories_df attaches "history_item_indices" containing
        only items purchased in strictly earlier invoices, truncated to the
        most recent max_history_len items. First-time orders receive
        [PAD_UNK_IDX].
      * latest_customer_histories_df stores each customer's most recent
        max_history_len purchased item indices across df for online
        serving lookups.

    Args:
        df: Cleaned transaction DataFrame containing "customer_id",
            "invoice", "invoice_date", "country", and "stock_code".
        item_to_idx: Mapping from "stock_code" to positive integer index (1..N).
        max_history_len: Maximum number of historical item indices to retain
            per customer sequence. Must be >= 1.

    Returns:
        A tuple (invoice_histories_df, latest_customer_histories_df) where:
            - invoice_histories_df has columns "customer_id" (Int64),
              "invoice" (Utf8), "invoice_date" (Datetime or Date),
              "country" (Utf8), "basket_items" (List[Int64]),
              "history_item_indices" (List[Int64]).
            - latest_customer_histories_df has columns "customer_id" (Int64),
              "history_item_indices" (List[Int64]).

    Raises:
        TypeError: If df is not a polars.DataFrame, item_to_idx has invalid
            types, max_history_len is not an int, "invoice_date" is not a
            Date/Datetime column, or non-null "customer_id" does not have an
            integer or float dtype.
        ValueError: If max_history_len < 1, required columns are missing,
            item_to_idx contains values <= 0 or > INT64_MAX, known-customer
            rows contain null "invoice" or "invoice_date", or "customer_id"
            contains NaN/inf/fractional values or values outside Int64 range.
    """
    _validate_dataframe(df, HISTORY_REQUIRED_COLUMNS, "customer histories")
    _validate_mapping(item_to_idx, "item_to_idx")
    _validate_positive_int(max_history_len, "max_history_len")
    _validate_temporal_column(df, "invoice_date", "customer histories")

    filtered_df = df.filter(pl.col("customer_id").is_not_null())
    if filtered_df.is_empty():
        return _empty_customer_histories(df.schema["invoice_date"])

    _validate_non_null_columns(filtered_df, ("invoice", "invoice_date"), "customer histories")

    invoices_df = _aggregate_invoice_baskets(filtered_df, item_to_idx)
    point_in_time_histories, latest_customer_ids, latest_histories = _accumulate_customer_histories(
        invoices_df,
        max_history_len,
    )

    invoice_histories_df = invoices_df.with_columns(
        pl.Series("history_item_indices", point_in_time_histories, dtype=pl.List(pl.Int64))
    ).select(
        [
            "customer_id",
            "invoice",
            "invoice_date",
            "country",
            "basket_items",
            "history_item_indices",
        ]
    )

    latest_customer_histories_df = pl.DataFrame(
        {
            "customer_id": pl.Series(latest_customer_ids, dtype=pl.Int64),
            "history_item_indices": pl.Series(latest_histories, dtype=pl.List(pl.Int64)),
        }
    )

    return invoice_histories_df, latest_customer_histories_df


def _prepare_ranking_inputs(
    invoice_histories_df: pl.DataFrame,
    country_to_idx: dict[str, int],
) -> pl.DataFrame:
    """Encode contextual ranking features ("country_idx" and "month") for invoices.

    Args:
        invoice_histories_df: Invoice-level DataFrame produced by
            ``build_customer_histories``.
        country_to_idx: Mapping from "country" to positive integer index (1..M).

    Returns:
        A Polars DataFrame containing "customer_id", "country_idx", "month",
        "basket_items", and "history_item_indices".
    """
    return invoice_histories_df.with_columns(
        pl.col("country")
        .cast(pl.Utf8)
        .replace_strict(country_to_idx, default=PAD_UNK_IDX, return_dtype=pl.Int64)
        .alias("country_idx"),
        pl.col("invoice_date").dt.month().cast(pl.Int8).alias("month"),
    ).select(
        [
            "customer_id",
            "country_idx",
            "month",
            "basket_items",
            "history_item_indices",
        ]
    )


def _sample_negatives(
    catalog: list[int],
    basket_set: set[int],
    num_negatives: int,
    rng: random.Random,
    negative_pool: list[int] | None,
) -> list[int]:
    """Sample distinct negative item indices excluded from the current basket.

    Uses ``rng.sample`` directly over negative_pool when the basket covers a
    large fraction of the catalog, and falls back to rejection sampling via
    ``rng.choice`` when negative_pool is None to avoid materializing full
    per-invoice catalog copies.

    Args:
        catalog: Sorted list of unique catalog item indices.
        basket_set: Set of item indices present in the current invoice basket.
        num_negatives: Number of distinct negative items to draw.
        rng: Seeded random.Random instance for deterministic sampling.
        negative_pool: Pre-filtered list of eligible negative items, or None
            to use rejection sampling over catalog.

    Returns:
        A list of num_negatives distinct item indices not in basket_set.
    """
    if negative_pool is not None:
        return rng.sample(negative_pool, num_negatives)

    sampled_negatives: list[int] = []
    sampled_set: set[int] = set()
    while len(sampled_negatives) < num_negatives:
        neg_item = rng.choice(catalog)
        if neg_item not in basket_set and neg_item not in sampled_set:
            sampled_set.add(neg_item)
            sampled_negatives.append(neg_item)
    return sampled_negatives


def _expand_invoice_examples(
    prepared_df: pl.DataFrame,
    catalog: list[int],
    num_negatives: int,
    seed: int,
) -> pl.DataFrame:
    """Expand prepared invoice rows into labeled positive and negative ranking rows.

    Args:
        prepared_df: DataFrame returned by ``_prepare_ranking_inputs``.
        catalog: Sorted list of unique in-catalog item indices.
        num_negatives: Number of negative candidates sampled per positive item.
        seed: Integer seed initializing the deterministic random generator.

    Returns:
        A Polars DataFrame matching RANKING_DATASET_SCHEMA.

    Raises:
        ValueError: If fewer than num_negatives catalog items exist outside an
            invoice's basket.
    """
    catalog_set = set(catalog)
    catalog_size = len(catalog)
    rng = random.Random(seed)

    customer_ids: list[int] = []
    country_indices: list[int] = []
    months: list[int] = []
    histories: list[list[int]] = []
    candidates: list[int] = []
    labels: list[int] = []

    for customer_id, country_idx, month, basket_items, history in prepared_df.iter_rows():
        basket_set = set(basket_items)
        available_negatives_count = len(catalog_set - basket_set)
        if available_negatives_count < num_negatives:
            raise ValueError(
                f"Not enough non-basket items ({available_negatives_count}) "
                f"to sample {num_negatives} negatives for customer {customer_id}"
            )

        # Materialize the negative pool only when basket coverage is high enough to make rejection sampling expensive.
        use_pool = len(basket_set) > (catalog_size // 2)
        negative_pool = [item for item in catalog if item not in basket_set] if use_pool else None

        for pos_item in basket_items:
            sampled_negatives = _sample_negatives(catalog, basket_set, num_negatives, rng, negative_pool)
            labeled_candidates = ((pos_item, POSITIVE_LABEL), *((neg, NEGATIVE_LABEL) for neg in sampled_negatives))
            for candidate_idx, label in labeled_candidates:
                customer_ids.append(customer_id)
                country_indices.append(country_idx)
                months.append(month)
                histories.append(history)
                candidates.append(candidate_idx)
                labels.append(label)

    return pl.DataFrame(
        {
            "customer_id": pl.Series(customer_ids, dtype=RANKING_DATASET_SCHEMA["customer_id"]),
            "country_idx": pl.Series(country_indices, dtype=RANKING_DATASET_SCHEMA["country_idx"]),
            "month": pl.Series(months, dtype=RANKING_DATASET_SCHEMA["month"]),
            "history_item_indices": pl.Series(histories, dtype=RANKING_DATASET_SCHEMA["history_item_indices"]),
            "candidate_item_idx": pl.Series(candidates, dtype=RANKING_DATASET_SCHEMA["candidate_item_idx"]),
            "label": pl.Series(labels, dtype=RANKING_DATASET_SCHEMA["label"]),
        }
    )


def _validate_and_cast_ranking_int_columns(invoice_histories_df: pl.DataFrame) -> pl.DataFrame:
    """Validate integer list contents and cast ranking integer columns to Int64.

    Ensures "basket_items" and "history_item_indices" contain neither null
    elements nor negative item indices (< PAD_UNK_IDX), and casts
    "customer_id", "basket_items", and "history_item_indices" to Int64 /
    List(Int64) without overflow.

    Args:
        invoice_histories_df: Non-empty invoice-level DataFrame whose columns
            have already passed dtype and top-level null validation.

    Returns:
        A Polars DataFrame with Int64-compatible "customer_id", "basket_items",
        and "history_item_indices" columns.

    Raises:
        ValueError: If list columns contain null elements or negative item
            indices, or if integer values exceed the Int64 range.
    """
    for list_column in ("basket_items", "history_item_indices"):
        has_inner_null = invoice_histories_df.select(
            pl.col(list_column).list.eval(pl.element().is_null()).list.any().any()
        ).item()
        if has_inner_null:
            raise ValueError(f'Column "{list_column}" contains null elements for ranking dataset')
        has_negative = invoice_histories_df.select(
            pl.col(list_column).list.eval(pl.element() < PAD_UNK_IDX).list.any().any()
        ).item()
        if has_negative:
            raise ValueError(f'Column "{list_column}" contains negative item indices for ranking dataset')

    try:
        return invoice_histories_df.with_columns(
            pl.col("customer_id").cast(pl.Int64),
            pl.col("basket_items").cast(pl.List(pl.Int64)),
            pl.col("history_item_indices").cast(pl.List(pl.Int64)),
        )
    except pl.exceptions.InvalidOperationError as exc:
        raise ValueError("Integer columns contain values outside the Int64 range for ranking dataset") from exc


def generate_ranking_dataset(
    invoice_histories_df: pl.DataFrame,
    item_to_idx: dict[str, int],
    country_to_idx: dict[str, int],
    num_negatives: int = DEFAULT_NUM_NEGATIVES,
    seed: int = DEFAULT_RANDOM_SEED,
) -> pl.DataFrame:
    """Generate labeled positive and negative candidate-ranking examples.

    Explodes "basket_items" to create positive examples ("label" = 1) for
    each purchased item in an invoice. For each positive example, samples
    num_negatives distinct negative candidate indices ("label" = 0) from
    ``item_to_idx.values()`` that are not present in that invoice's
    "basket_items", using a deterministic RNG seeded with seed. Also
    encodes "country" via country_to_idx (defaulting to PAD_UNK_IDX)
    and extracts "month" (1..12) from "invoice_date" as a seasonal feature.

    Args:
        invoice_histories_df: Invoice-level DataFrame produced by
            ``build_customer_histories``.
        item_to_idx: Mapping from "stock_code" to positive integer index (1..N).
        country_to_idx: Mapping from "country" to positive integer index (1..M).
        num_negatives: Number of negative samples generated per positive item.
            Must be >= 1.
        seed: Random seed for deterministic negative sampling.

    Returns:
        A Polars DataFrame with schema:
            - "customer_id" (Int64)
            - "country_idx" (Int64)
            - "month" (Int8)
            - "history_item_indices" (List[Int64])
            - "candidate_item_idx" (Int64)
            - "label" (Int8)

    Raises:
        TypeError: If invoice_histories_df is not a polars.DataFrame,
            item_to_idx or country_to_idx has invalid types, num_negatives or
            seed is not an int, "invoice_date" is not a Date/Datetime column,
            "customer_id" is not an integer column, or "basket_items" /
            "history_item_indices" are not List of integer columns.
        ValueError: If num_negatives < 1, required columns are missing,
            mappings contain values <= 0 or > INT64_MAX, required columns or
            list entries contain nulls, list entries contain negative item
            indices, integer values overflow Int64, or the item catalog is too
            small to sample num_negatives non-basket items.
    """
    _validate_dataframe(invoice_histories_df, RANKING_REQUIRED_COLUMNS, "ranking dataset")
    _validate_mapping(item_to_idx, "item_to_idx")
    _validate_mapping(country_to_idx, "country_to_idx")
    _validate_positive_int(num_negatives, "num_negatives")
    _validate_int(seed, "seed")
    _validate_temporal_column(invoice_histories_df, "invoice_date", "ranking dataset")
    _validate_int_list_columns(invoice_histories_df, ("basket_items", "history_item_indices"), "ranking dataset")
    if not invoice_histories_df.schema["customer_id"].is_integer():
        raise TypeError(
            f'Column "customer_id" must have an integer dtype for ranking dataset, '
            f"got {invoice_histories_df.schema['customer_id']}"
        )

    if invoice_histories_df.is_empty():
        return pl.DataFrame(schema=RANKING_DATASET_SCHEMA)

    _validate_non_null_columns(
        invoice_histories_df,
        ("customer_id", "invoice_date", "basket_items", "history_item_indices"),
        "ranking dataset",
    )
    validated_df = _validate_and_cast_ranking_int_columns(invoice_histories_df)

    catalog = sorted(set(item_to_idx.values()))
    if len(catalog) < num_negatives:
        raise ValueError(f"Item catalog size ({len(catalog)}) is too small to sample {num_negatives} negatives")

    prepared_df = _prepare_ranking_inputs(validated_df, country_to_idx)
    return _expand_invoice_examples(prepared_df, catalog, num_negatives, seed)


def _save_serving_artifacts(
    artifacts_dir: str | Path,
    popularity_df: pl.DataFrame,
    mappings: dict[str, dict[str, int]],
    customer_histories_df: pl.DataFrame,
) -> None:
    """Persist online serving artifacts to disk.

    Writes "popularity.parquet", "mappings.json", and
    "customer_histories.parquet" into artifacts_dir, creating parent
    directories as needed.

    Args:
        artifacts_dir: Destination directory path as a str or pathlib.Path.
        popularity_df: Popularity Baseline DataFrame from
            ``build_popularity_baseline``.
        mappings: Dictionary with "item_to_idx" and "country_to_idx" from
            ``build_id_mappings``.
        customer_histories_df: Latest per-customer history DataFrame from
            ``build_customer_histories``.

    Raises:
        TypeError: If artifacts_dir is neither a str nor a pathlib.Path.
        ValueError: If artifacts_dir is empty or whitespace-only.
        NotADirectoryError: If artifacts_dir exists and is not a directory.
    """
    output_dir = _validate_artifacts_dir(artifacts_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    popularity_df.write_parquet(output_dir / POPULARITY_ARTIFACT_FILENAME)
    (output_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(
        json.dumps(mappings, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    customer_histories_df.write_parquet(output_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)


def main(
    df: pl.DataFrame | None = None,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    max_history_len: int = DEFAULT_MAX_HISTORY_LEN,
    num_negatives: int = DEFAULT_NUM_NEGATIVES,
    seed: int = DEFAULT_RANDOM_SEED,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the end-to-end feature engineering pipeline.

    Loads cleaned transactions (via ``retail_ranker.data.main`` if df is
    not provided), performs the chronological split, builds the Popularity
    Baseline, fits ID mappings strictly on the training split, constructs
    point-in-time and latest customer histories, and generates labeled
    train/test ranking datasets. Optionally persists serving artifacts
    ("popularity.parquet", "mappings.json", and "customer_histories.parquet")
    to artifacts_dir.

    Point-in-time histories are computed across the full chronologically sorted
    timeline using training-fitted item_to_idx and partitioned by training
    invoice membership so returning customers in the test split retain their
    strictly prior purchase histories without leaking any future transactions
    into training or evaluation rows.

    Args:
        df: Optional pre-cleaned Polars DataFrame. If None, loads data via
            ``retail_ranker.data.main()``.
        train_fraction: Fraction of the timeline used for training.
        max_history_len: Maximum purchase history length per customer.
        num_negatives: Number of negative samples per positive interaction.
        seed: Random seed for reproducible negative sampling.
        artifacts_dir: Optional directory path where "popularity.parquet",
            "mappings.json", and "customer_histories.parquet" are saved.

    Returns:
        A dictionary containing:
            - "train_ranking": Training ranking DataFrame.
            - "test_ranking": Test ranking DataFrame.
            - "popularity": Popularity Baseline DataFrame.
            - "mappings": Dict with "item_to_idx" and "country_to_idx".
            - "customer_histories": Latest per-customer history DataFrame.

    Raises:
        TypeError: If any input argument has an invalid type.
        ValueError: If data validation, splitting, or negative sampling fails.
        NotADirectoryError: If artifacts_dir points to an existing non-directory.
    """
    _validate_train_fraction(train_fraction)
    _validate_positive_int(max_history_len, "max_history_len")
    _validate_positive_int(num_negatives, "num_negatives")
    _validate_int(seed, "seed")
    validated_artifacts_dir = _validate_artifacts_dir(artifacts_dir) if artifacts_dir is not None else None

    cleaned_df = load_cleaned_data() if df is None else df
    train_df, _ = temporal_train_test_split(cleaned_df, train_fraction=train_fraction)
    popularity_df = build_popularity_baseline(train_df)
    mappings = build_id_mappings(train_df)
    item_to_idx = mappings["item_to_idx"]
    country_to_idx = mappings["country_to_idx"]

    all_invoice_histories_df, latest_customer_histories_df = build_customer_histories(
        cleaned_df,
        item_to_idx=item_to_idx,
        max_history_len=max_history_len,
    )

    train_invoices = train_df.select(pl.col("invoice").cast(pl.Utf8)).unique()
    train_invoice_histories_df = all_invoice_histories_df.join(train_invoices, on="invoice", how="semi")
    test_invoice_histories_df = all_invoice_histories_df.join(train_invoices, on="invoice", how="anti")

    train_ranking_df = generate_ranking_dataset(
        train_invoice_histories_df,
        item_to_idx=item_to_idx,
        country_to_idx=country_to_idx,
        num_negatives=num_negatives,
        seed=seed,
    )
    test_ranking_df = generate_ranking_dataset(
        test_invoice_histories_df,
        item_to_idx=item_to_idx,
        country_to_idx=country_to_idx,
        num_negatives=num_negatives,
        seed=seed,
    )

    if validated_artifacts_dir is not None:
        _save_serving_artifacts(validated_artifacts_dir, popularity_df, mappings, latest_customer_histories_df)

    return {
        "train_ranking": train_ranking_df,
        "test_ranking": test_ranking_df,
        "popularity": popularity_df,
        "mappings": mappings,
        "customer_histories": latest_customer_histories_df,
    }


if __name__ == "__main__":  # pragma: no cover
    main()
