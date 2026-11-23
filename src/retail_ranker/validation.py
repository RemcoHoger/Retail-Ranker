"""Shared input validation helpers for the retail-ranker package.

This module centralizes Polars DataFrame, numeric hyperparameter, ID mapping,
ranking schema, and artifact-directory validation reused across
``retail_ranker.data``, ``retail_ranker.features``, ``retail_ranker.models``,
``retail_ranker.evaluation``, and ``retail_ranker.training``.

Dependencies:
 * polars (schema and null checks on eager DataFrames)

Design choices:
 * Kept strictly free of PyTorch, scikit-learn, and MLflow imports so light
   modules (data preprocessing, feature engineering, and online serving) do not
   incur unnecessary heavy import overhead.
 * Rejects Python booleans wherever integer or real-number parameters are
   expected because ``isinstance(True, int)`` is ``True`` in Python.
"""

import math
from pathlib import Path

import polars as pl

PAD_UNK_IDX = 0
INT64_MAX = (1 << 63) - 1
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
NUM_MONTHS = 12

RANKING_MODEL_REQUIRED_COLUMNS = frozenset(
    {"candidate_item_idx", "history_item_indices", "country_idx", "month", "label"}
)
RANKING_INT_COLUMNS = ("candidate_item_idx", "country_idx", "month", "label")


def validate_dataframe(
    df: pl.DataFrame,
    required_columns: frozenset[str] = frozenset(),
    context: str = "",
    *,
    allow_empty: bool = True,
) -> None:
    """Ensure df is an eager Polars DataFrame matching schema and emptiness rules.

    Args:
        df: Candidate DataFrame object to validate.
        required_columns: Column names required for the downstream operation.
        context: Optional short operation name included in error messages.
        allow_empty: When False, raises ValueError if df has zero rows.

    Raises:
        TypeError: If df is not a polars.DataFrame.
        ValueError: If required columns are missing or df is empty when
            allow_empty is False.
    """
    if not isinstance(df, pl.DataFrame):
        if context:
            raise TypeError(f"Expected a polars.DataFrame for {context}, got {type(df)}")
        raise TypeError(f"Expected a Polars DataFrame, got {type(df).__name__}.")

    if required_columns:
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            suffix = f" for {context}" if context else ""
            raise ValueError(f"Missing required columns{suffix}: {missing_columns}")

    if not allow_empty and df.is_empty():
        suffix = f" for {context}" if context else ""
        raise ValueError(f"Input DataFrame is empty{suffix}")


def validate_int(value: int, name: str) -> None:
    """Ensure a parameter is an int (excluding bool).

    Args:
        value: Candidate integer parameter value.
        name: Parameter name included in error messages.

    Raises:
        TypeError: If value is a bool or not an int.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value)}")


def validate_positive_int(value: int, name: str) -> None:
    """Ensure a configuration parameter is a strictly positive integer.

    Args:
        value: Candidate integer parameter value.
        name: Parameter name included in error messages.

    Raises:
        TypeError: If value is a bool or not an int.
        ValueError: If value is less than 1.
    """
    validate_int(value, name)
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def validate_real_number(value: float, name: str) -> None:
    """Ensure a parameter is a finite real number (excluding bool).

    Args:
        value: Candidate numeric parameter.
        name: Parameter name included in error messages.

    Raises:
        TypeError: If value is a bool or not an int/float.
        ValueError: If value is NaN or infinite.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value)}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


def validate_artifacts_dir(artifacts_dir: str | Path) -> Path:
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


def validate_id_mapping(
    mapping: dict[str, int],
    name: str,
    *,
    require_unique_indices: bool = False,
) -> None:
    """Ensure a token-to-index lookup maps strings to positive Int64 integers.

    Args:
        mapping: Candidate mapping dictionary.
        name: Mapping name included in error messages.
        require_unique_indices: When True, also raises ValueError if two
            different tokens map to the same integer index.

    Raises:
        TypeError: If mapping is not a dict, any key is not a str, or any
            value is a bool or not an int.
        ValueError: If any mapped index is <= PAD_UNK_IDX (0), > INT64_MAX,
            or duplicated when require_unique_indices is True.
    """
    if not isinstance(mapping, dict):
        raise TypeError(f"Expected {name} to be a dict, got {type(mapping)}")

    seen_indices: set[int] = set()
    for token, idx in mapping.items():
        if not isinstance(token, str):
            raise TypeError(f"Keys in {name} must be str, got {type(token)}")
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(f"Values in {name} must be int, got {type(idx)} for key {token!r}")
        if idx <= PAD_UNK_IDX:
            raise ValueError(f"Values in {name} must be > {PAD_UNK_IDX} (reserved for padding/unk), got {idx}")
        if idx > INT64_MAX:
            raise ValueError(f"Values in {name} must be <= {INT64_MAX} (Int64 max), got {idx}")
        if require_unique_indices:
            if idx in seen_indices:
                raise ValueError(f"Duplicate index {idx} found in {name}")
            seen_indices.add(idx)


def validate_mappings_dict(
    mappings: dict[str, dict[str, int]],
    *,
    require_unique_indices: bool = True,
) -> None:
    """Validate a combined mappings dictionary containing item and country tables.

    Args:
        mappings: Dictionary expected to contain "item_to_idx" and
            "country_to_idx".
        require_unique_indices: Whether both mappings must be injective.

    Raises:
        ValueError: If mappings is not a dict or is missing required keys,
            or if index values fail validation.
        TypeError: If mapping entries have invalid key or value types.
    """
    if not isinstance(mappings, dict) or "item_to_idx" not in mappings or "country_to_idx" not in mappings:
        raise ValueError('mappings must be a dict containing "item_to_idx" and "country_to_idx"')
    validate_id_mapping(mappings["item_to_idx"], "item_to_idx", require_unique_indices=require_unique_indices)
    validate_id_mapping(mappings["country_to_idx"], "country_to_idx", require_unique_indices=require_unique_indices)


def validate_ranking_dataframe(df: pl.DataFrame, context: str) -> None:
    """Validate schema, dtypes, nulls, and value bounds of a ranking DataFrame.

    Args:
        df: Candidate ranking DataFrame matching RANKING_DATASET_SCHEMA.
        context: Short operation name included in error messages.

    Raises:
        TypeError: If df is not a polars.DataFrame or required columns have
            non-integer / non-list-of-integer dtypes.
        ValueError: If df is empty, missing columns, contains top-level or
            inner-list nulls, negative indices, out-of-range months, or
            non-binary labels.
    """
    validate_dataframe(df, RANKING_MODEL_REQUIRED_COLUMNS, context, allow_empty=False)

    for column in RANKING_INT_COLUMNS:
        dtype = df.schema[column]
        if not dtype.is_integer():
            raise TypeError(f'Column "{column}" must have an integer dtype for {context}, got {dtype}')

    history_dtype = df.schema["history_item_indices"]
    if not isinstance(history_dtype, pl.List) or not history_dtype.inner.is_integer():
        raise TypeError(
            f'Column "history_item_indices" must have a List of integer dtype for {context}, got {history_dtype}'
        )

    for column in sorted(RANKING_MODEL_REQUIRED_COLUMNS):
        if df[column].null_count() > 0:
            raise ValueError(f'Column "{column}" contains null values for {context}')

    exploded_history = df["history_item_indices"].list.explode()
    if exploded_history.null_count() > 0:
        raise ValueError(f'Column "history_item_indices" contains null elements for {context}')
    min_history_idx = exploded_history.min()
    if min_history_idx is not None and min_history_idx < PAD_UNK_IDX:
        raise ValueError(
            f'Column "history_item_indices" contains negative item indices ({min_history_idx}) for {context}'
        )

    min_candidate = df["candidate_item_idx"].min()
    if min_candidate < PAD_UNK_IDX:
        raise ValueError(f'Column "candidate_item_idx" contains negative indices ({min_candidate}) for {context}')

    min_country = df["country_idx"].min()
    if min_country < PAD_UNK_IDX:
        raise ValueError(f'Column "country_idx" contains negative indices ({min_country}) for {context}')

    min_month = df["month"].min()
    max_month = df["month"].max()
    if min_month < PAD_UNK_IDX or max_month > NUM_MONTHS:
        raise ValueError(
            f'Column "month" must be in [{PAD_UNK_IDX}, {NUM_MONTHS}] for {context}, got [{min_month}, {max_month}]'
        )

    has_invalid_label = df.select(
        ((pl.col("label") != NEGATIVE_LABEL) & (pl.col("label") != POSITIVE_LABEL)).any()
    ).item()
    if has_invalid_label:
        raise ValueError(f'Column "label" must contain only {NEGATIVE_LABEL} or {POSITIVE_LABEL} for {context}')
