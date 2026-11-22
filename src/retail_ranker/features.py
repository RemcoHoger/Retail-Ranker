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

Design choices:
 * Chronological splitting via a cutoff timestamp prevents temporal data leakage
   and guarantees that all line items belonging to a single invoice stay in the
   same split.
 * Popularity is measured by unique order count (``invoice.n_unique()``) rather
   than summed "quantity" so bulk wholesale orders do not skew item rankings.
   Anonymous transactions ("customer_id" is null) are retained here because
   they represent ~22% of valid demand and improve cold-start recommendations.
 * Purchase histories are built strictly from orders prior to the current
   invoice to prevent target leakage, capped at MAX_HISTORY_LEN most recent
   items, and padded with [0] for first-time customers so PyTorch mean
   pooling operates without empty-sequence errors.
 * Because Online Retail II contains purchase logs without impression/click logs,
   explicit negatives are sampled uniformly from in-catalog items not present in
   the customer's current basket using a fixed RNG seed for reproducibility.
"""

from pathlib import Path
from typing import Any

import polars as pl

from retail_ranker.data import main as load_cleaned_data

DEFAULT_TRAIN_FRACTION = 0.8
DEFAULT_MAX_HISTORY_LEN = 50
DEFAULT_NUM_NEGATIVES = 4
DEFAULT_RANDOM_SEED = 42
PAD_UNK_IDX = 0
GLOBAL_COUNTRY_KEY = "__GLOBAL__"


def temporal_train_test_split(
    df: pl.DataFrame,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split cleaned transactions chronologically without data leakage.

    Computes a cutoff timestamp at the train_fraction quantile of
    "invoice_date" and assigns all rows with "invoice_date" < cutoff to the
    training set and "invoice_date" >= cutoff to the test set. Splitting on
    timestamp rather than row index ensures that an entire invoice remains in a
    single split. Retains rows where "customer_id" is null.

    Args:
        df: Cleaned Polars DataFrame produced by retail_ranker.data.
            Must contain "invoice_date" and "invoice".
        train_fraction: Fraction of the timeline allocated to training.
            Must satisfy 0.0 < train_fraction < 1.0.

    Returns:
        A tuple (train_df, test_df) of Polars DataFrames.

    Raises:
        TypeError: If df is not a polars.DataFrame.
        ValueError: If train_fraction is not in (0, 1) or df is empty.
    """
    if not isinstance(df, pl.DataFrame):
        raise TypeError(f"Expected df to be a polars.DataFrame, got {type(df)}")
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")
    if df.is_empty():
        raise ValueError("Input DataFrame is empty; cannot perform train/test split")

    required_columns = {"invoice_date", "invoice"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns for train/test split: {missing_columns}")

    cutoff_timestamp = df.select(pl.col("invoice_date").quantile(train_fraction)).item()
    train_df = df.filter(pl.col("invoice_date") < cutoff_timestamp)
    test_df = df.filter(pl.col("invoice_date") >= cutoff_timestamp)

    return train_df, test_df


def _get_invoice_per_country_score(train_df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute normalized item popularity scores per country.

    Args:
        train_df: Chronological training DataFrame containing "country",
            "stock_code", and "invoice".

    Returns:
        A Polars DataFrame with schema:
            - "country" (Utf8)
            - "stock_code" (Utf8)
            - "popularity_score" (Float64)

    Raises:
        TypeError: If train_df is not a polars.DataFrame.
        ValueError: If required columns are missing or train_df is empty.
    """
    # Count unique invoices per (country, stock_code)
    country_item_counts = (
        train_df.groupby(["country", "stock_code"])
        .agg(pl.col("invoice").n_unique().alias("order_count"))
    )

    # Normalize scores within each country
    country_max_counts = (
        country_item_counts.groupby("country")
        .agg(pl.col("order_count").max().alias("max_order_count"))
    )
    country_item_scores = (
        country_item_counts.join(country_max_counts, on="country")
        .with_columns(
            (pl.col("order_count") / pl.col("max_order_count")).alias("popularity_score")
        )
        .select(["country", "stock_code", "popularity_score"])
    )

    return country_item_scores


def build_popularity_baseline(train_df: pl.DataFrame) -> pl.DataFrame:
    """Compute normalized item popularity scores per country and globally.

    Uses all rows in train_df to count unique orders ("invoice") per
    ("country", "stock_code"). Scores are normalized to (0, 1] within each
    country by dividing by that country's maximum order count. Also appends a
    GLOBAL_COUNTRY_KEY ("__GLOBAL__") fallback aggregated across all
    countries for unseen countries or "Unspecified".

    Args:
        train_df: Chronological training DataFrame containing "country",
            "stock_code", and "invoice".

    Returns:
        A Polars DataFrame with schema:
            - "country" (Utf8)
            - "stock_code" (Utf8)
            - "popularity_score" (Float64)

    Raises:
        TypeError: If train_df is not a polars.DataFrame.
        ValueError: If required columns are missing or train_df is empty.
    """
    if not isinstance(train_df, pl.DataFrame):
        raise TypeError(f"Expected train_df to be a polars.DataFrame, got {type(train_df)}")
    if train_df.is_empty():
        raise ValueError("Input training DataFrame is empty; cannot compute popularity baseline")

    required_columns = {"country", "stock_code", "invoice"}
    missing_columns = required_columns - set(train_df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns for popularity baseline: {missing_columns}")

    # Count unique invoices per (country, stock_code)
    country_item_counts = (
        train_df.groupby(["country", "stock_code"])
        .agg(pl.col("invoice").n_unique().alias("order_count"))
    )

    # Normalize scores within each country
    country_max_counts = (
        country_item_counts.groupby("country")
        .agg(pl.col("order_count").max().alias("max_order_count"))
    )
    country_item_scores = (
        country_item_counts.join(country_max_counts, on="country")
        .with_columns(
            (pl.col("order_count") / pl.col("max_order_count")).alias("popularity_score")
        )
        .select(["country", "stock_code", "popularity_score"])
    )

    # Compute global popularity scores
    global_item_counts = (
        train_df.groupby("stock_code")
        .agg(pl.col("invoice").n_unique().alias("global_order_count"))
    )
    global_max_count = global_item_counts.select(pl.col("global_order_count").max()).item()
    global_item_scores = (
        global_item_counts.with_columns(
            (pl.col("global_order_count") / global_max_count).alias("popularity_score")
        )
        .with_columns(pl.lit(GLOBAL_COUNTRY_KEY).alias("country"))
        .select(["country", "stock_code", "popularity_score"])
    )

    # Combine country-specific and global scores
    popularity_baseline_df = pl.concat([country_item_scores, global_item_scores], how="vertical")

    return popularity_baseline_df


def build_id_mappings(train_df: pl.DataFrame) -> dict[str, dict[str, int]]:
    """Build deterministic string-to-integer ID mappings from training data.

    Fits item_to_idx on sorted unique "stock_code" values (mapped to
    1..N) and country_to_idx on sorted unique "country" values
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
    if not isinstance(train_df, pl.DataFrame):
        raise TypeError(f"Expected train_df to be a polars.DataFrame, got {type(train_df)}")
    if train_df.is_empty():
        raise ValueError("Input training DataFrame is empty; cannot compute ID mappings")

    required_columns = {"country", "stock_code"}
    missing_columns = required_columns - set(train_df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns for ID mappings: {missing_columns}")

    item_to_idx = {
        stock_code: idx + 1
        for idx, stock_code in enumerate(sorted(train_df["stock_code"].unique()))
    }
    country_to_idx = {
        country: idx + 1
        for idx, country in enumerate(sorted(train_df["country"].unique()))
    }

    return {"item_to_idx": item_to_idx, "country_to_idx": country_to_idx}


def build_customer_histories(
    df: pl.DataFrame,
    item_to_idx: dict[str, int],
    max_history_len: int = DEFAULT_MAX_HISTORY_LEN,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Construct point-in-time and latest customer purchase histories.

    Filters out rows with null "customer_id", maps "stock_code" to integer
    indices using item_to_idx (defaulting unseen codes to PAD_UNK_IDX),
    and aggregates transactions to invoice-level baskets.

    For each customer's chronologically ordered invoices:
      1. invoice_histories_df attaches "history_item_indices" containing
         only items purchased in strictly earlier invoices, truncated to the
         most recent max_history_len items. First-time orders receive
         [PAD_UNK_IDX].
      2. latest_customer_histories_df stores each customer's most recent
         max_history_len purchased item indices across df for online
         serving lookups.

    Args:
        df: Cleaned transaction DataFrame containing "customer_id",
            "invoice", "invoice_date", "country", and "stock_code".
        item_to_idx: Mapping from "stock_code" to integer index (1..N).
        max_history_len: Maximum number of historical item indices to retain
            per customer sequence. Must be >= 1.

    Returns:
        A tuple (invoice_histories_df, latest_customer_histories_df) where:
            - invoice_histories_df has columns "customer_id" (Int64),
              "invoice" (Utf8), "invoice_date" (Datetime), "country" (Utf8),
              "basket_items" (List[Int64]), "history_item_indices" (List[Int64]).
            - latest_customer_histories_df has columns "customer_id" (Int64),
              "history_item_indices" (List[Int64]).

    Raises:
        TypeError: If df is not a polars.DataFrame.
        ValueError: If max_history_len < 1 or required columns are missing.
    """
    raise NotImplementedError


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
        item_to_idx: Mapping from "stock_code" to integer index (1..N).
        country_to_idx: Mapping from "country" to integer index (1..M).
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
        TypeError: If invoice_histories_df is not a polars.DataFrame.
        ValueError: If num_negatives < 1 or the item catalog is too small
            to sample num_negatives non-basket items.
    """
    raise NotImplementedError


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
    Baseline, fits ID mappings on the training split, constructs point-in-time
    and latest customer histories, and generates labeled train/test ranking
    datasets. Optionally persists serving artifacts ("popularity.parquet",
    "mappings.json", and "customer_histories.parquet") to artifacts_dir.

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
    """
    raise NotImplementedError


if __name__ == "__main__":  # pragma: no cover
    main()