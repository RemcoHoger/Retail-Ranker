"""Unit tests for ``src/retail_ranker/validation.py``.

Covers Polars DataFrame schema/emptiness validation, integer and finite real
number checks (including boolean rejection), artifact directory validation,
ID mapping validation (with and without uniqueness enforcement), combined
mappings dictionary validation, and ranking DataFrame schema/value validation.

Dependencies:
    - ``pytest``, ``numpy``, ``polars``, ``pandas``, and ``pathlib``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from retail_ranker.validation import (
    INT64_MAX,
    NEGATIVE_LABEL,
    NUM_MONTHS,
    PAD_UNK_IDX,
    POSITIVE_LABEL,
    validate_artifacts_dir,
    validate_dataframe,
    validate_id_mapping,
    validate_int,
    validate_mappings_dict,
    validate_positive_int,
    validate_ranking_dataframe,
    validate_real_number,
)


def _make_valid_ranking_df() -> pl.DataFrame:
    """Create a minimal valid ranking DataFrame matching RANKING_MODEL_REQUIRED_COLUMNS."""
    return pl.DataFrame(
        {
            "candidate_item_idx": pl.Series([1, 2, 0], dtype=pl.Int64),
            "history_item_indices": pl.Series([[0], [1, 2], [3]], dtype=pl.List(pl.Int64)),
            "country_idx": pl.Series([1, 0, 2], dtype=pl.Int64),
            "month": pl.Series([0, 6, NUM_MONTHS], dtype=pl.Int64),
            "label": pl.Series([POSITIVE_LABEL, NEGATIVE_LABEL, NEGATIVE_LABEL], dtype=pl.Int8),
        }
    )


# ---------------------------------------------------------------------------
# validate_dataframe
# ---------------------------------------------------------------------------


def test_validate_dataframe_accepts_valid_frames():
    df = pl.DataFrame({"a": [1, 2], "b": ["x", "y"], "extra": [3.0, 4.0]})
    validate_dataframe(df)
    validate_dataframe(df, frozenset({"a", "b"}), "test op", allow_empty=False)

    empty = pl.DataFrame({"a": pl.Series([], dtype=pl.Int64)})
    validate_dataframe(empty, frozenset({"a"}), allow_empty=True)


@pytest.mark.parametrize(
    "bad_df", [None, {"a": [1]}, [1, 2], pd.DataFrame({"a": [1]}), pl.DataFrame({"a": [1]}).lazy()]
)
def test_validate_dataframe_rejects_non_dataframe_with_and_without_context(bad_df):
    with pytest.raises(TypeError, match="Expected a Polars DataFrame"):
        validate_dataframe(bad_df)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Expected a polars.DataFrame for custom op"):
        validate_dataframe(bad_df, context="custom op")  # type: ignore[arg-type]


def test_validate_dataframe_rejects_missing_columns_and_empty_frame():
    df = pl.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="Missing required columns:"):
        validate_dataframe(df, frozenset({"a", "b"}))

    with pytest.raises(ValueError, match="Missing required columns for scoring:"):
        validate_dataframe(df, frozenset({"a", "b"}), context="scoring")

    empty = pl.DataFrame({"a": pl.Series([], dtype=pl.Int64)})
    with pytest.raises(ValueError, match=r"^Input DataFrame is empty$"):
        validate_dataframe(empty, frozenset({"a"}), allow_empty=False)

    with pytest.raises(ValueError, match="Input DataFrame is empty for training"):
        validate_dataframe(empty, frozenset({"a"}), context="training", allow_empty=False)


# ---------------------------------------------------------------------------
# validate_int, validate_positive_int, validate_real_number
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [-100, -1, 0, 1, 42, 10**12])
def test_validate_int_accepts_integers(value: int):
    validate_int(value, "seed")


@pytest.mark.parametrize("bad_value", [True, False, 1.0, "1", None, [1], np.int64(1)])
def test_validate_int_rejects_booleans_and_non_ints(bad_value):
    with pytest.raises(TypeError, match="seed must be an int"):
        validate_int(bad_value, "seed")  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [1, 2, 1000, INT64_MAX])
def test_validate_positive_int_accepts_positive_integers(value: int):
    validate_positive_int(value, "epochs")


@pytest.mark.parametrize("bad_value", [True, False, 2.0, "2", None, np.int64(2)])
def test_validate_positive_int_rejects_non_ints(bad_value):
    with pytest.raises(TypeError, match="epochs must be an int"):
        validate_positive_int(bad_value, "epochs")  # type: ignore[arg-type]


@pytest.mark.parametrize("non_positive", [0, -1, -999])
def test_validate_positive_int_rejects_zero_and_negative(non_positive: int):
    with pytest.raises(ValueError, match="epochs must be >= 1"):
        validate_positive_int(non_positive, "epochs")


@pytest.mark.parametrize("value", [-1e9, -1, -0.0, 0, 0.0, 0.25, 42, 1e12])
def test_validate_real_number_accepts_finite_ints_and_floats(value: float):
    validate_real_number(value, "learning_rate")


@pytest.mark.parametrize("bad_value", [True, False, "0.1", None, 1 + 2j, [0.1]])
def test_validate_real_number_rejects_booleans_and_non_numbers(bad_value):
    with pytest.raises(TypeError, match="learning_rate must be a real number"):
        validate_real_number(bad_value, "learning_rate")  # type: ignore[arg-type]


@pytest.mark.parametrize("non_finite", [float("nan"), float("inf"), float("-inf")])
def test_validate_real_number_rejects_non_finite_values(non_finite: float):
    with pytest.raises(ValueError, match="learning_rate must be finite"):
        validate_real_number(non_finite, "learning_rate")


# ---------------------------------------------------------------------------
# validate_artifacts_dir
# ---------------------------------------------------------------------------


def test_validate_artifacts_dir_accepts_existing_and_nonexistent_str_and_path(tmp_path: Path):
    existing_dir = tmp_path / "existing"
    existing_dir.mkdir()
    missing_dir = tmp_path / "new_nested" / "dir"

    assert validate_artifacts_dir(existing_dir) == existing_dir
    assert validate_artifacts_dir(str(existing_dir)) == existing_dir
    assert validate_artifacts_dir(missing_dir) == missing_dir
    assert validate_artifacts_dir(str(missing_dir)) == missing_dir


@pytest.mark.parametrize("bad_dir", [None, 123, ["models"], {"path": "models"}])
def test_validate_artifacts_dir_rejects_invalid_types(bad_dir):
    with pytest.raises(TypeError, match="artifacts_dir must be a str or Path"):
        validate_artifacts_dir(bad_dir)  # type: ignore[arg-type]


@pytest.mark.parametrize("blank_dir", ["", "   ", "\t\n", Path("   ")])
def test_validate_artifacts_dir_rejects_empty_or_whitespace(blank_dir: str | Path):
    with pytest.raises(ValueError, match="artifacts_dir cannot be empty or whitespace"):
        validate_artifacts_dir(blank_dir)


def test_validate_artifacts_dir_rejects_existing_file(tmp_path: Path):
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("data", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="exists and is not a directory"):
        validate_artifacts_dir(file_path)

    with pytest.raises(NotADirectoryError, match="exists and is not a directory"):
        validate_artifacts_dir(str(file_path))


# ---------------------------------------------------------------------------
# validate_id_mapping & validate_mappings_dict
# ---------------------------------------------------------------------------


def test_validate_id_mapping_accepts_valid_mappings_and_boundary_values():
    validate_id_mapping({}, "item_to_idx")
    validate_id_mapping({"A": 1, "B": INT64_MAX}, "item_to_idx", require_unique_indices=True)
    # Duplicate indices are permitted when require_unique_indices is False.
    validate_id_mapping({"A": 1, "B": 1}, "item_to_idx", require_unique_indices=False)


def test_validate_id_mapping_rejects_invalid_types_bounds_and_duplicates():
    for bad_mapping in (None, [("A", 1)], {"A"}, "A"):
        with pytest.raises(TypeError, match="Expected item_to_idx to be a dict"):
            validate_id_mapping(bad_mapping, "item_to_idx")  # type: ignore[arg-type]

    for bad_key_mapping in ({1: 1}, {None: 1}, {("A",): 1}):
        with pytest.raises(TypeError, match="Keys in item_to_idx must be str"):
            validate_id_mapping(bad_key_mapping, "item_to_idx")  # type: ignore[arg-type]

    for bad_val_mapping in ({"A": True}, {"A": False}, {"A": 1.0}, {"A": "1"}, {"A": None}):
        with pytest.raises(TypeError, match="Values in item_to_idx must be int"):
            validate_id_mapping(bad_val_mapping, "item_to_idx")  # type: ignore[arg-type]

    for non_positive in ({"A": PAD_UNK_IDX}, {"A": -1}, {"A": -100}):
        with pytest.raises(ValueError, match="reserved for padding/unk"):
            validate_id_mapping(non_positive, "item_to_idx")

    with pytest.raises(ValueError, match="Int64 max"):
        validate_id_mapping({"A": INT64_MAX + 1}, "item_to_idx")

    with pytest.raises(ValueError, match="Duplicate index 2 found in item_to_idx"):
        validate_id_mapping({"A": 1, "B": 2, "C": 2}, "item_to_idx", require_unique_indices=True)


def test_validate_mappings_dict_accepts_valid_and_rejects_invalid():
    valid = {"item_to_idx": {"SKU_A": 1, "SKU_B": 2}, "country_to_idx": {"UK": 1, "France": 2}}
    validate_mappings_dict(valid)

    duplicate_mappings = {"item_to_idx": {"SKU_A": 1, "SKU_B": 1}, "country_to_idx": {"UK": 1}}
    validate_mappings_dict(duplicate_mappings, require_unique_indices=False)
    with pytest.raises(ValueError, match="Duplicate index 1 found in item_to_idx"):
        validate_mappings_dict(duplicate_mappings, require_unique_indices=True)

    for bad_mappings in (None, [], {}, {"item_to_idx": {}}, {"country_to_idx": {}}):
        with pytest.raises(ValueError, match='mappings must be a dict containing "item_to_idx" and "country_to_idx"'):
            validate_mappings_dict(bad_mappings)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Duplicate index 1 found in country_to_idx"):
        validate_mappings_dict({"item_to_idx": {"A": 1}, "country_to_idx": {"UK": 1, "FR": 1}})

    with pytest.raises(TypeError, match="Expected item_to_idx to be a dict"):
        validate_mappings_dict({"item_to_idx": "bad", "country_to_idx": {"UK": 1}})  # type: ignore[dict-item]

    with pytest.raises(TypeError, match="Values in country_to_idx must be int"):
        validate_mappings_dict({"item_to_idx": {"A": 1}, "country_to_idx": {"UK": True}})  # type: ignore[dict-item]


# ---------------------------------------------------------------------------
# validate_ranking_dataframe
# ---------------------------------------------------------------------------


def test_validate_ranking_dataframe_accepts_valid_schema_and_integer_variants():
    df = _make_valid_ranking_df()
    validate_ranking_dataframe(df, "unit test")

    # Alternative integer dtypes, empty history lists (all-empty hits min_history_idx is None), and extra columns.
    alt_df = pl.DataFrame(
        {
            "candidate_item_idx": pl.Series([0, 5], dtype=pl.UInt32),
            "history_item_indices": pl.Series([[], []], dtype=pl.List(pl.Int32)),
            "country_idx": pl.Series([0, 1], dtype=pl.Int16),
            "month": pl.Series([1, 12], dtype=pl.UInt8),
            "label": pl.Series([0, 1], dtype=pl.Int64),
            "customer_id": pl.Series([100, 200], dtype=pl.Int64),
        }
    )
    validate_ranking_dataframe(alt_df, "unit test")

    # Mixed empty and populated history lists alongside single-row boundary.
    mixed_df = df.with_columns(pl.Series("history_item_indices", [[], [1, 2], []], dtype=pl.List(pl.Int64)))
    validate_ranking_dataframe(mixed_df, "unit test")
    validate_ranking_dataframe(mixed_df.head(1), "unit test")


def test_validate_ranking_dataframe_rejects_bad_container_empty_and_missing_columns():
    with pytest.raises(TypeError, match="polars.DataFrame for unit test"):
        validate_ranking_dataframe(None, "unit test")  # type: ignore[arg-type]

    valid = _make_valid_ranking_df()
    with pytest.raises(ValueError, match="Input DataFrame is empty for unit test"):
        validate_ranking_dataframe(valid.head(0), "unit test")

    for col in ("candidate_item_idx", "history_item_indices", "country_idx", "month", "label"):
        with pytest.raises(ValueError, match="Missing required columns for unit test"):
            validate_ranking_dataframe(valid.drop(col), "unit test")


@pytest.mark.parametrize("col", ["candidate_item_idx", "country_idx", "month", "label"])
def test_validate_ranking_dataframe_rejects_non_integer_scalar_columns(col: str):
    valid = _make_valid_ranking_df()
    for bad_series in (
        pl.Series(col, [1.0, 0.0, 1.0], dtype=pl.Float64),
        pl.Series(col, ["1", "0", "1"], dtype=pl.Utf8),
        pl.Series(col, [True, False, True], dtype=pl.Boolean),
    ):
        with pytest.raises(TypeError, match=f'Column "{col}" must have an integer dtype for unit test'):
            validate_ranking_dataframe(valid.with_columns(bad_series), "unit test")


def test_validate_ranking_dataframe_rejects_invalid_history_dtype():
    valid = _make_valid_ranking_df()
    for bad_history in (
        pl.Series("history_item_indices", [1, 2, 3], dtype=pl.Int64),
        pl.Series("history_item_indices", [[1], [2], [3]], dtype=pl.Array(pl.Int64, 1)),
        pl.Series("history_item_indices", [[1.0], [2.0], [3.0]], dtype=pl.List(pl.Float64)),
        pl.Series("history_item_indices", [["1"], ["2"], ["3"]], dtype=pl.List(pl.Utf8)),
        pl.Series("history_item_indices", [[True], [False], [True]], dtype=pl.List(pl.Boolean)),
    ):
        with pytest.raises(
            TypeError, match='Column "history_item_indices" must have a List of integer dtype for unit test'
        ):
            validate_ranking_dataframe(valid.with_columns(bad_history), "unit test")


@pytest.mark.parametrize("col", ["candidate_item_idx", "history_item_indices", "country_idx", "month", "label"])
def test_validate_ranking_dataframe_rejects_top_level_nulls(col: str):
    valid = _make_valid_ranking_df()
    null_col = pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col(col)).alias(col)
    with pytest.raises(ValueError, match=f'Column "{col}" contains null values for unit test'):
        validate_ranking_dataframe(valid.with_columns(null_col), "unit test")


def test_validate_ranking_dataframe_rejects_inner_nulls_and_out_of_bounds_values():
    valid = _make_valid_ranking_df()

    # Null element inside history list.
    inner_null = valid.with_columns(pl.Series("history_item_indices", [[1, None], [2], [3]], dtype=pl.List(pl.Int64)))
    with pytest.raises(ValueError, match='Column "history_item_indices" contains null elements for unit test'):
        validate_ranking_dataframe(inner_null, "unit test")

    # Negative history index.
    neg_history = valid.with_columns(pl.Series("history_item_indices", [[1, -1], [2], [3]], dtype=pl.List(pl.Int64)))
    with pytest.raises(ValueError, match='Column "history_item_indices" contains negative item indices'):
        validate_ranking_dataframe(neg_history, "unit test")

    # Negative candidate index.
    neg_candidate = valid.with_columns(pl.Series("candidate_item_idx", [-1, 2, 0], dtype=pl.Int64))
    with pytest.raises(ValueError, match='Column "candidate_item_idx" contains negative indices'):
        validate_ranking_dataframe(neg_candidate, "unit test")

    # Negative country index.
    neg_country = valid.with_columns(pl.Series("country_idx", [1, -2, 0], dtype=pl.Int64))
    with pytest.raises(ValueError, match='Column "country_idx" contains negative indices'):
        validate_ranking_dataframe(neg_country, "unit test")

    # Out-of-range month (< 0 or > 12).
    for bad_months in ([-1, 1, 2], [1, 13, 2]):
        bad_month_df = valid.with_columns(pl.Series("month", bad_months, dtype=pl.Int64))
        with pytest.raises(ValueError, match=f'Column "month" must be in \\[{PAD_UNK_IDX}, {NUM_MONTHS}\\]'):
            validate_ranking_dataframe(bad_month_df, "unit test")

    # Non-binary labels.
    for bad_labels in ([0, 2, 1], [-1, 0, 1]):
        bad_label_df = valid.with_columns(pl.Series("label", bad_labels, dtype=pl.Int64))
        with pytest.raises(ValueError, match='Column "label" must contain only 0 or 1'):
            validate_ranking_dataframe(bad_label_df, "unit test")
