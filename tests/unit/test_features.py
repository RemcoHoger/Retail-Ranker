"""Unit tests for "src/retail_ranker/features.py".

Covers chronological train/test splitting, per-country and global popularity
baseline scoring, deterministic ID mapping construction, point-in-time and
latest customer purchase history construction, candidate-ranking dataset
generation (both rejection and pool negative sampling), serving artifact
persistence, and full end-to-end pipeline execution via ``main``.

Dependencies:
    - pytest, polars, pandas, datetime, json, pathlib, random, and unittest.mock.
"""

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import random
from unittest import mock

import pandas as pd
import polars as pl
import pytest

from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    GLOBAL_COUNTRY_KEY,
    INT64_MAX,
    MAPPINGS_ARTIFACT_FILENAME,
    NEGATIVE_LABEL,
    PAD_UNK_IDX,
    POPULARITY_ARTIFACT_FILENAME,
    POSITIVE_LABEL,
    RANKING_DATASET_SCHEMA,
    _accumulate_customer_histories,
    _sample_negatives,
    _save_serving_artifacts,
    build_customer_histories,
    build_id_mappings,
    build_popularity_baseline,
    generate_ranking_dataset,
    main,
    temporal_train_test_split,
)


def _make_transactions(rows: list[tuple[int | float | None, str, datetime, str, str]]) -> pl.DataFrame:
    """Create a cleaned-style transactions Polars DataFrame from compact tuples."""
    if not rows:
        return pl.DataFrame(
            schema={
                "customer_id": pl.Int64,
                "invoice": pl.Utf8,
                "invoice_date": pl.Datetime,
                "country": pl.Utf8,
                "stock_code": pl.Utf8,
            }
        )
    customer_ids, invoices, dates, countries, stock_codes = zip(*rows)
    return pl.DataFrame(
        {
            "customer_id": list(customer_ids),
            "invoice": list(invoices),
            "invoice_date": list(dates),
            "country": list(countries),
            "stock_code": list(stock_codes),
        }
    )


def _make_end_to_end_df() -> pl.DataFrame:
    """Build a realistic multi-customer, multi-country dataset spanning train and test windows."""
    return _make_transactions(
        [
            # Training window (8 rows -> 80% of 10 rows fall before Dec 9)
            (100, "INV01", datetime(2010, 1, 1, 9, 0), "United Kingdom", "SKU_A"),
            (100, "INV01", datetime(2010, 1, 1, 9, 0), "United Kingdom", "SKU_B"),
            (100, "INV02", datetime(2010, 2, 1, 10, 0), "United Kingdom", "SKU_C"),
            (200, "INV03", datetime(2010, 3, 1, 11, 0), "France", "SKU_D"),
            (200, "INV04", datetime(2010, 4, 1, 12, 0), "France", "SKU_E"),
            (None, "INV05", datetime(2010, 5, 1, 13, 0), "United Kingdom", "SKU_F"),
            (None, "INV06", datetime(2010, 6, 1, 14, 0), "Germany", "SKU_A"),
            (300, "INV07", datetime(2010, 7, 1, 15, 0), "Germany", "SKU_G"),
            # Test window (3 rows -> returning customer 100, new customer 400 with unseen SKU/country, anonymous)
            (100, "INV08", datetime(2010, 11, 1, 9, 0), "United Kingdom", "SKU_D"),
            (400, "INV09", datetime(2010, 12, 1, 10, 0), "Spain", "SKU_NEW"),
            (400, "INV10", datetime(2010, 12, 5, 11, 0), "Spain", "SKU_A"),
            (None, "INV11", datetime(2010, 12, 6, 12, 0), "Spain", "SKU_B"),
        ]
    )


# ---------------------------------------------------------------------------
# temporal_train_test_split
# ---------------------------------------------------------------------------


def test_temporal_train_test_split_splits_chronologically_and_preserves_invoice_integrity():
    t1 = datetime(2010, 1, 1, 10, 0)
    t2 = datetime(2010, 2, 1, 10, 0)
    t3 = datetime(2010, 3, 1, 10, 0)
    t4 = datetime(2010, 4, 1, 10, 0)
    # Intentionally unsorted input with multi-line invoice at cutoff timestamp t4 and null customer_id.
    df = _make_transactions(
        [
            (100, "INV4", t4, "UK", "A"),
            (None, "INV1", t1, "UK", "B"),
            (100, "INV4", t4, "UK", "C"),
            (200, "INV3", t3, "France", "D"),
            (None, "INV2", t2, "UK", "E"),
        ]
    )

    train_df, test_df = temporal_train_test_split(df, train_fraction=0.6)

    assert train_df.height + test_df.height == df.height
    assert train_df["invoice_date"].max() < test_df["invoice_date"].min()
    assert set(train_df["invoice"].to_list()).isdisjoint(
        set(test_df["invoice"].to_list()))
    assert test_df.filter(pl.col("invoice") == "INV4").height == 2
    assert train_df.filter(pl.col("customer_id").is_null()).height == 2
    assert train_df.schema == df.schema
    assert test_df.schema == df.schema


def test_temporal_train_test_split_handles_boundary_edge_cases():
    dt = datetime(2010, 1, 1, 8, 0)

    # Single-row input puts the single row in test_df (>= cutoff).
    single = _make_transactions([(1, "INV1", dt, "UK", "A")])
    train_single, test_single = temporal_train_test_split(
        single, train_fraction=0.8)
    assert train_single.height == 0
    assert test_single.equals(single)

    # All identical timestamps -> entire dataset stays together in test_df.
    identical = _make_transactions(
        [(1, "INV1", dt, "UK", "A"), (2, "INV2", dt, "UK", "B")])
    train_same, test_same = temporal_train_test_split(
        identical, train_fraction=0.5)
    assert train_same.height == 0
    assert test_same.height == 2

    # Extreme fractions near 0 and 1.
    multi = _make_transactions(
        [(i, f"INV{i}", dt + timedelta(days=i), "UK", "A") for i in range(10)])
    train_low, test_low = temporal_train_test_split(
        multi, train_fraction=0.0001)
    assert train_low.height == 0 and test_low.height == 10

    train_high, test_high = temporal_train_test_split(
        multi, train_fraction=0.9999)
    assert train_high.height == 9 and test_high.height == 1

    # pl.Date invoice_date is supported cleanly.
    date_df = pl.DataFrame(
        {
            "invoice": ["INV1", "INV2", "INV3", "INV4"],
            "invoice_date": [date(2010, 1, 1), date(2010, 1, 2), date(2010, 1, 3), date(2010, 1, 4)],
        }
    )
    train_date, test_date = temporal_train_test_split(
        date_df, train_fraction=0.5)
    assert train_date.height == 2 and test_date.height == 2
    assert train_date["invoice_date"].max() < test_date["invoice_date"].min()


def test_temporal_train_test_split_keeps_multi_timestamp_invoices_intact():
    # Real Online Retail II contains multi-timestamp invoices (e.g. minute rollovers during checkout).
    # Invoice INV2 spans 10:00 and 10:05; both lines must stay in the same split with zero invoice overlap.
    df = _make_transactions(
        [
            (100, "INV1", datetime(2010, 1, 1, 10, 0), "UK", "A"),
            (100, "INV2", datetime(2010, 1, 2, 10, 0), "UK", "B"),
            (100, "INV2", datetime(2010, 1, 2, 10, 5), "UK", "C"),
            (200, "INV3", datetime(2010, 1, 3, 10, 0), "UK", "D"),
            (300, "INV4", datetime(2010, 1, 4, 10, 0), "UK", "E"),
        ]
    )

    train_df, test_df = temporal_train_test_split(df, train_fraction=0.5)

    assert train_df.height + test_df.height == df.height
    assert set(train_df["invoice"].to_list()).isdisjoint(
        set(test_df["invoice"].to_list()))
    assert train_df.filter(pl.col("invoice") == "INV2").height in (0, 2)
    assert test_df.filter(pl.col("invoice") == "INV2").height in (0, 2)

    # Single multi-timestamp invoice stays together in test_df (never producing empty test_df).
    single_multi = _make_transactions(
        [
            (100, "INV1", datetime(2010, 1, 1, 10, 0), "UK", "A"),
            (100, "INV1", datetime(2010, 1, 1, 10, 5), "UK", "B"),
        ]
    )
    tr_single, te_single = temporal_train_test_split(
        single_multi, train_fraction=0.8)
    assert tr_single.height == 0 and te_single.height == 2


def test_temporal_train_test_split_scales_to_large_inputs():
    base = datetime(2010, 1, 1, 0, 0)
    n_rows = 10_000
    large = pl.DataFrame(
        {
            "invoice": [f"INV{i // 2}" for i in range(n_rows)],
            "invoice_date": [base + timedelta(minutes=(i // 2)) for i in range(n_rows)],
        }
    )

    train_df, test_df = temporal_train_test_split(large, train_fraction=0.8)

    assert train_df.height + test_df.height == n_rows
    assert train_df["invoice_date"].max() < test_df["invoice_date"].min()
    assert set(train_df["invoice"].to_list()).isdisjoint(
        set(test_df["invoice"].to_list()))


@pytest.mark.parametrize(
    "bad_df", [None, {"invoice": ["1"]}, ["1"], pd.DataFrame(
        {"invoice": ["1"]}), pl.DataFrame().lazy()]
)
def test_temporal_train_test_split_rejects_non_dataframe(bad_df):
    with pytest.raises(TypeError, match="polars.DataFrame"):
        temporal_train_test_split(bad_df)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_fraction", [True, False, "0.8", None, [0.8]])
def test_temporal_train_test_split_rejects_non_numeric_train_fraction(bad_fraction):
    df = _make_transactions([(1, "INV1", datetime(2010, 1, 1), "UK", "A")])
    with pytest.raises(TypeError, match="train_fraction must be a float"):
        # type: ignore[arg-type]
        temporal_train_test_split(df, train_fraction=bad_fraction)


@pytest.mark.parametrize("bad_fraction", [0.0, 1.0, -0.1, 1.5, 0, 1, float("nan"), float("inf"), float("-inf")])
def test_temporal_train_test_split_rejects_out_of_range_train_fraction(bad_fraction):
    df = _make_transactions([(1, "INV1", datetime(2010, 1, 1), "UK", "A")])
    with pytest.raises(ValueError, match="train_fraction must be in"):
        temporal_train_test_split(df, train_fraction=bad_fraction)


def test_temporal_train_test_split_rejects_empty_missing_columns_null_and_bad_dtype_dates():
    empty = _make_transactions([])
    with pytest.raises(ValueError, match="Input DataFrame is empty"):
        temporal_train_test_split(empty)

    with pytest.raises(ValueError, match="Missing required columns"):
        temporal_train_test_split(pl.DataFrame({"invoice": ["INV1"]}))

    with pytest.raises(ValueError, match="Missing required columns"):
        temporal_train_test_split(pl.DataFrame(
            {"invoice_date": [datetime(2010, 1, 1)]}))

    null_invoices = pl.DataFrame(
        {"invoice": ["INV1", None], "invoice_date": [
            datetime(2010, 1, 1), datetime(2010, 1, 2)]}
    )
    with pytest.raises(ValueError, match='Column "invoice" contains null values for train/test split'):
        temporal_train_test_split(null_invoices)

    null_dates = pl.DataFrame(
        {"invoice": ["INV1", "INV2"], "invoice_date": [datetime(2010, 1, 1), None]})
    with pytest.raises(ValueError, match='Column "invoice_date" contains null values for train/test split'):
        temporal_train_test_split(null_dates)

    all_null_dates = pl.DataFrame(
        {"invoice": ["INV1"], "invoice_date": pl.Series([None], dtype=pl.Datetime)})
    with pytest.raises(ValueError, match='Column "invoice_date" contains null values for train/test split'):
        temporal_train_test_split(all_null_dates)

    for bad_dates in (
        pl.DataFrame({"invoice": ["INV1", "INV2"], "invoice_date": [
                     "2010-01-01", "2010-01-02"]}),
        pl.DataFrame({"invoice": ["INV1", "INV2"], "invoice_date": [1, 2]}),
        pl.DataFrame({"invoice": ["INV1", "INV2"],
                     "invoice_date": [True, False]}),
    ):
        with pytest.raises(TypeError, match='Column "invoice_date" must have a Date or Datetime dtype'):
            temporal_train_test_split(bad_dates)


# ---------------------------------------------------------------------------
# build_popularity_baseline
# ---------------------------------------------------------------------------


def test_build_popularity_baseline_computes_country_and_global_normalized_scores():
    dt = datetime(2010, 1, 1)
    # UK: SKU_A in 2 unique invoices (including duplicate line in INV1 and anonymous INV2), SKU_B in 1 invoice.
    # France: SKU_B in 2 unique invoices (bulk duplicate rows in INV4 still count as 1 order), SKU_C in 1 invoice.
    # Global: SKU_B has 3 unique invoices (score 1.0), SKU_A has 2 (2/3), SKU_C has 1 (1/3).
    df = _make_transactions(
        [
            (100, "INV1", dt, "United Kingdom", "SKU_A"),
            # duplicate line on same invoice
            (100, "INV1", dt, "United Kingdom", "SKU_A"),
            # anonymous transaction retained
            (None, "INV2", dt, "United Kingdom", "SKU_A"),
            (100, "INV3", dt, "United Kingdom", "SKU_B"),
            (200, "INV4", dt, "France", "SKU_B"),
            (200, "INV4", dt, "France", "SKU_B"),
            (200, "INV5", dt, "France", "SKU_B"),
            (None, "INV6", dt, "France", "SKU_C"),
        ]
    )

    result = build_popularity_baseline(df)

    assert result.schema == {"country": pl.Utf8,
                             "stock_code": pl.Utf8, "popularity_score": pl.Float64}
    # Verify deterministic sorting: country asc, popularity_score desc, stock_code asc.
    assert result.equals(build_popularity_baseline(df))
    assert result.select(["country", "stock_code"]).to_dicts() == [
        {"country": "France", "stock_code": "SKU_B"},
        {"country": "France", "stock_code": "SKU_C"},
        {"country": "United Kingdom", "stock_code": "SKU_A"},
        {"country": "United Kingdom", "stock_code": "SKU_B"},
        {"country": GLOBAL_COUNTRY_KEY, "stock_code": "SKU_B"},
        {"country": GLOBAL_COUNTRY_KEY, "stock_code": "SKU_A"},
        {"country": GLOBAL_COUNTRY_KEY, "stock_code": "SKU_C"},
    ]
    scores = {(row["country"], row["stock_code"]): row["popularity_score"]
              for row in result.to_dicts()}
    assert scores[("United Kingdom", "SKU_A")] == pytest.approx(1.0)
    assert scores[("United Kingdom", "SKU_B")] == pytest.approx(0.5)
    assert scores[("France", "SKU_B")] == pytest.approx(1.0)
    assert scores[("France", "SKU_C")] == pytest.approx(0.5)
    assert scores[(GLOBAL_COUNTRY_KEY, "SKU_B")] == pytest.approx(1.0)
    assert scores[(GLOBAL_COUNTRY_KEY, "SKU_A")] == pytest.approx(2.0 / 3.0)
    assert scores[(GLOBAL_COUNTRY_KEY, "SKU_C")] == pytest.approx(1.0 / 3.0)
    assert len(scores) == 7


def test_build_popularity_baseline_handles_single_row_ties_unspecified_and_large_input():
    dt = datetime(2010, 1, 1)

    single = _make_transactions([(1, "INV1", dt, "Unspecified", "SKU_1")])
    single_res = build_popularity_baseline(single)
    assert single_res.height == 2
    assert set(single_res["country"].to_list()) == {
        "Unspecified", GLOBAL_COUNTRY_KEY}
    assert single_res["popularity_score"].to_list() == [1.0, 1.0]

    # Ties for first place within a country all get 1.0.
    ties = _make_transactions(
        [
            (1, "INV1", dt, "UK", "A"),
            (2, "INV2", dt, "UK", "B"),
        ]
    )
    ties_res = build_popularity_baseline(ties)
    assert all(
        score == 1.0 for score in ties_res["popularity_score"].to_list())

    # Partial and all-null country values do not produce a null country bucket, yet still contribute to __GLOBAL__.
    partial_null_country = pl.DataFrame(
        {"country": ["UK", None], "stock_code": [
            "A", "B"], "invoice": ["INV1", "INV2"]}
    )
    partial_res = build_popularity_baseline(partial_null_country)
    assert partial_res["country"].null_count() == 0
    assert set(partial_res["country"].to_list()) == {"UK", GLOBAL_COUNTRY_KEY}
    assert set(partial_res.filter(pl.col("country") == GLOBAL_COUNTRY_KEY)[
               "stock_code"].to_list()) == {"A", "B"}

    all_null_country = pl.DataFrame(
        {"country": [None], "stock_code": ["A"], "invoice": ["INV1"]})
    all_null_res = build_popularity_baseline(all_null_country)
    assert all_null_res.schema == {
        "country": pl.Utf8, "stock_code": pl.Utf8, "popularity_score": pl.Float64}
    assert all_null_res.to_dicts() == [
        {"country": GLOBAL_COUNTRY_KEY, "stock_code": "A", "popularity_score": 1.0}]

    # Large dataset invariants & deterministic ordering across repeated runs.
    n_rows = 10_000
    countries = ["UK", "France", "Germany", "EIRE", "Netherlands"]
    large = pl.DataFrame(
        {
            "country": [countries[i % len(countries)] for i in range(n_rows)],
            "stock_code": [f"SKU_{i % 50}" for i in range(n_rows)],
            "invoice": [f"INV_{i // 3}" for i in range(n_rows)],
        }
    )
    large_res = build_popularity_baseline(large)
    assert large_res.equals(build_popularity_baseline(large))
    assert (large_res["popularity_score"] > 0.0).all()
    assert (large_res["popularity_score"] <= 1.0).all()
    per_country_max = large_res.group_by("country").agg(
        pl.col("popularity_score").max().alias("m"))
    assert all(m == pytest.approx(1.0) for m in per_country_max["m"].to_list())
    assert GLOBAL_COUNTRY_KEY in set(large_res["country"].to_list())


def test_build_popularity_baseline_rejects_invalid_inputs():
    for bad_df in (None, {"country": ["UK"]}, pd.DataFrame({"country": ["UK"]}), pl.DataFrame().lazy()):
        with pytest.raises(TypeError, match="polars.DataFrame"):
            build_popularity_baseline(bad_df)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Input training DataFrame is empty"):
        build_popularity_baseline(_make_transactions([]))

    base = pl.DataFrame(
        {"country": ["UK"], "stock_code": ["A"], "invoice": ["1"]})
    for col in ("country", "stock_code", "invoice"):
        with pytest.raises(ValueError, match="Missing required columns"):
            build_popularity_baseline(base.drop(col))

    with pytest.raises(ValueError, match='Column "stock_code" contains null values for popularity baseline'):
        build_popularity_baseline(pl.DataFrame(
            {"country": ["UK"], "stock_code": [None], "invoice": ["1"]}))

    with pytest.raises(ValueError, match='Column "invoice" contains null values for popularity baseline'):
        build_popularity_baseline(pl.DataFrame(
            {"country": ["UK"], "stock_code": ["A"], "invoice": [None]}))

    with pytest.raises(
        ValueError, match=f'Column "country" cannot contain reserved key "{GLOBAL_COUNTRY_KEY}" for popularity baseline'
    ):
        build_popularity_baseline(
            pl.DataFrame({"country": [GLOBAL_COUNTRY_KEY, "UK"], "stock_code": [
                         "A", "B"], "invoice": ["1", "2"]})
        )


# ---------------------------------------------------------------------------
# build_id_mappings
# ---------------------------------------------------------------------------


def test_build_id_mappings_creates_deterministic_one_based_mappings():
    df_order_a = pl.DataFrame(
        {
            "stock_code": ["85123A", "22041", "85123A", "15056bl", "85123a"],
            "country": ["United Kingdom", "France", "EIRE", "United Kingdom", "France"],
        }
    )
    df_order_b = df_order_a.reverse()

    mappings_a = build_id_mappings(df_order_a)
    mappings_b = build_id_mappings(df_order_b)

    assert mappings_a == mappings_b
    assert set(mappings_a.keys()) == {"item_to_idx", "country_to_idx"}
    assert mappings_a["item_to_idx"] == {
        "15056bl": 1,
        "22041": 2,
        "85123A": 3,
        "85123a": 4,
    }
    assert mappings_a["country_to_idx"] == {
        "EIRE": 1,
        "France": 2,
        "United Kingdom": 3,
    }
    assert PAD_UNK_IDX not in mappings_a["item_to_idx"].values()
    assert PAD_UNK_IDX not in mappings_a["country_to_idx"].values()


def test_build_id_mappings_handles_single_nulls_and_large_vocab():
    single = pl.DataFrame({"stock_code": ["A"], "country": ["UK"]})
    assert build_id_mappings(single) == {"item_to_idx": {
        "A": 1}, "country_to_idx": {"UK": 1}}

    # Mixed nulls are dropped so None is never mapped to a positive index.
    mixed_nulls = pl.DataFrame(
        {"stock_code": ["B", None, "A"], "country": [None, "UK", "France"]})
    assert build_id_mappings(mixed_nulls) == {
        "item_to_idx": {"A": 1, "B": 2},
        "country_to_idx": {"France": 1, "UK": 2},
    }

    # All-null column produces empty dict without crashing.
    all_nulls = pl.DataFrame(
        {"stock_code": [None, None], "country": [None, None]})
    assert build_id_mappings(all_nulls) == {
        "item_to_idx": {}, "country_to_idx": {}}

    # Non-string stock codes are cast to str keys for JSON compatibility.
    int_codes = pl.DataFrame(
        {"stock_code": [200, 100], "country": ["UK", "France"]})
    assert build_id_mappings(int_codes) == {
        "item_to_idx": {"100": 1, "200": 2},
        "country_to_idx": {"France": 1, "UK": 2},
    }

    # Large vocabulary.
    n_items = 5_000
    large = pl.DataFrame(
        {
            "stock_code": [f"SKU_{i:05d}" for i in reversed(range(n_items))],
            "country": [f"C_{i % 50:02d}" for i in range(n_items)],
        }
    )
    large_map = build_id_mappings(large)
    assert len(large_map["item_to_idx"]) == n_items
    assert list(large_map["item_to_idx"].values()
                ) == list(range(1, n_items + 1))
    assert len(large_map["country_to_idx"]) == 50


def test_build_id_mappings_rejects_invalid_inputs():
    for bad_df in (None, {"stock_code": ["A"]}, pd.DataFrame({"stock_code": ["A"]}), pl.DataFrame().lazy()):
        with pytest.raises(TypeError, match="polars.DataFrame"):
            build_id_mappings(bad_df)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Input training DataFrame is empty"):
        build_id_mappings(
            pl.DataFrame({"stock_code": pl.Series([], dtype=pl.Utf8),
                         "country": pl.Series([], dtype=pl.Utf8)})
        )

    with pytest.raises(ValueError, match="Missing required columns"):
        build_id_mappings(pl.DataFrame({"stock_code": ["A"]}))

    with pytest.raises(ValueError, match="Missing required columns"):
        build_id_mappings(pl.DataFrame({"country": ["UK"]}))


# ---------------------------------------------------------------------------
# build_customer_histories & helpers
# ---------------------------------------------------------------------------


def test_build_customer_histories_builds_strictly_point_in_time_and_latest_histories():
    item_to_idx = {"A": 1, "B": 2, "C": 3, "D": 4}
    # Deliberately unsorted rows, float customer_id, anonymous rows, duplicate item within invoice, unseen item "Z".
    df = _make_transactions(
        [
            (100.0, "INV3", datetime(2010, 3, 1, 10, 0), "UK", "D"),
            (None, "INV_ANON", datetime(2010, 1, 1, 8, 0), "UK", "A"),
            (100.0, "INV1", datetime(2010, 1, 1, 9, 0), "UK", "A"),
            (100.0, "INV1", datetime(2010, 1, 1, 9, 0), "UK", "B"),
            (100.0, "INV1", datetime(2010, 1, 1, 9, 0),
             "UK", "A"),  # duplicate within INV1
            (200.0, "INV4", datetime(2010, 1, 5, 9, 0),
             "France", "Z"),  # unseen item -> 0
            (100.0, "INV2", datetime(2010, 2, 1, 9, 0), "UK", "C"),
            # repeat purchase across invoices kept
            (100.0, "INV2", datetime(2010, 2, 1, 9, 0), "UK", "A"),
        ]
    )

    invoice_histories, latest_histories = build_customer_histories(
        df, item_to_idx, max_history_len=10)

    assert invoice_histories.schema == {
        "customer_id": pl.Int64,
        "invoice": pl.Utf8,
        "invoice_date": df.schema["invoice_date"],
        "country": pl.Utf8,
        "basket_items": pl.List(pl.Int64),
        "history_item_indices": pl.List(pl.Int64),
    }
    assert latest_histories.schema == {
        "customer_id": pl.Int64,
        "history_item_indices": pl.List(pl.Int64),
    }

    rows = invoice_histories.to_dicts()
    assert len(rows) == 4
    # Customer 100 chronological invoices: INV1 -> INV2 -> INV3
    assert rows[0]["customer_id"] == 100 and rows[0]["invoice"] == "INV1"
    assert rows[0]["basket_items"] == [1, 2]
    assert rows[0]["history_item_indices"] == [PAD_UNK_IDX]

    assert rows[1]["customer_id"] == 100 and rows[1]["invoice"] == "INV2"
    assert rows[1]["basket_items"] == [3, 1]
    assert rows[1]["history_item_indices"] == [1, 2]

    assert rows[2]["customer_id"] == 100 and rows[2]["invoice"] == "INV3"
    assert rows[2]["basket_items"] == [4]
    assert rows[2]["history_item_indices"] == [1, 2, 3, 1]

    # Customer 200 single invoice with unseen item -> basket [0], history [0]
    assert rows[3]["customer_id"] == 200 and rows[3]["invoice"] == "INV4"
    assert rows[3]["basket_items"] == [PAD_UNK_IDX]
    assert rows[3]["history_item_indices"] == [PAD_UNK_IDX]

    # Latest histories for online serving
    latest_map = {row["customer_id"]: row["history_item_indices"]
                  for row in latest_histories.to_dicts()}
    assert latest_map == {100: [1, 2, 3, 1, 4], 200: [PAD_UNK_IDX]}


def test_build_customer_histories_truncates_to_max_history_len_and_breaks_timestamp_ties():
    item_to_idx = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
    same_dt = datetime(2010, 1, 1, 12, 0)
    df = _make_transactions(
        [
            (10, "INV_B", same_dt, "UK", "C"),
            (10, "INV_B", same_dt, "UK", "D"),
            (10, "INV_A", same_dt, "UK", "A"),
            (10, "INV_A", same_dt, "UK", "B"),
            (10, "INV_C", same_dt, "UK", "E"),
        ]
    )

    # max_history_len = 3 truncates rolling history to most recent 3 items.
    inv_hist, latest_hist = build_customer_histories(
        df, item_to_idx, max_history_len=3)
    assert inv_hist["invoice"].to_list() == ["INV_A", "INV_B", "INV_C"]
    assert inv_hist["history_item_indices"].to_list() == [
        [PAD_UNK_IDX],
        [1, 2],
        [2, 3, 4],
    ]
    assert latest_hist["history_item_indices"].to_list() == [[3, 4, 5]]

    # Boundary: max_history_len = 1.
    inv_hist_1, latest_hist_1 = build_customer_histories(
        df, item_to_idx, max_history_len=1)
    assert inv_hist_1["history_item_indices"].to_list() == [
        [PAD_UNK_IDX], [2], [4]]
    assert latest_hist_1["history_item_indices"].to_list() == [[5]]


def test_build_customer_histories_handles_empty_all_anonymous_empty_mapping_and_large_input():
    # Empty input preserves schemas and invoice_date dtype.
    empty = _make_transactions([])
    inv_empty, latest_empty = build_customer_histories(empty, {"A": 1})
    assert inv_empty.height == 0 and latest_empty.height == 0
    assert inv_empty.schema["invoice_date"] == empty.schema["invoice_date"]
    assert latest_empty.schema == {
        "customer_id": pl.Int64, "history_item_indices": pl.List(pl.Int64)}

    # All-anonymous rows produce empty outputs.
    anon_only = _make_transactions(
        [(None, "INV1", datetime(2010, 1, 1), "UK", "A"),
         (None, "INV2", datetime(2010, 1, 2), "UK", "B")]
    )
    inv_anon, latest_anon = build_customer_histories(
        anon_only, {"A": 1, "B": 2})
    assert inv_anon.height == 0 and latest_anon.height == 0

    # Empty item_to_idx maps all stock codes to PAD_UNK_IDX.
    one_row = _make_transactions(
        [(1, "INV1", datetime(2010, 1, 1), "UK", "A")])
    inv_unk, latest_unk = build_customer_histories(one_row, {})
    assert inv_unk["basket_items"].to_list() == [[PAD_UNK_IDX]]
    assert latest_unk["history_item_indices"].to_list() == [[PAD_UNK_IDX]]

    # Null stock_code (both pl.Utf8 and pl.Null dtypes) and all-null country default cleanly with Utf8 schema.
    null_sku_and_country = pl.DataFrame(
        {
            "customer_id": [1],
            "invoice": ["INV1"],
            "invoice_date": [datetime(2010, 1, 1)],
            "country": [None],
            "stock_code": [None],
        }
    )
    inv_null_sku, latest_null_sku = build_customer_histories(
        null_sku_and_country, {"A": 1})
    assert inv_null_sku.schema["country"] == pl.Utf8
    assert inv_null_sku["basket_items"].to_list() == [[PAD_UNK_IDX]]
    assert latest_null_sku["history_item_indices"].to_list() == [[PAD_UNK_IDX]]

    # Helper directly on empty invoices DataFrame covers empty-loop exit.
    empty_invoices = pl.DataFrame(
        schema={"customer_id": pl.Int64, "basket_items": pl.List(pl.Int64)})
    assert _accumulate_customer_histories(
        empty_invoices, max_history_len=5) == ([], [], [])

    # Large dataset scalability & history-length cap.
    base = datetime(2010, 1, 1)
    n_customers = 200
    n_invoices_per_customer = 10
    rows = [
        (c, f"INV_{c}_{k:02d}", base +
         timedelta(days=k), "UK", f"SKU_{(c + k) % 30}")
        for c in range(1, n_customers + 1)
        for k in range(n_invoices_per_customer)
    ]
    large_df = _make_transactions(rows)
    large_map = {f"SKU_{i}": i + 1 for i in range(30)}
    inv_large, latest_large = build_customer_histories(
        large_df, large_map, max_history_len=5)
    assert inv_large.height == n_customers * n_invoices_per_customer
    assert latest_large.height == n_customers
    assert all(1 <= len(h) <=
               5 for h in inv_large["history_item_indices"].to_list())
    assert all(
        len(h) == 5 for h in latest_large["history_item_indices"].to_list())


def test_build_customer_histories_rejects_invalid_inputs():
    valid_df = _make_transactions(
        [(1, "INV1", datetime(2010, 1, 1), "UK", "A")])

    for bad_df in (None, {"customer_id": [1]}, pd.DataFrame({"customer_id": [1]}), valid_df.lazy()):
        with pytest.raises(TypeError, match="polars.DataFrame"):
            # type: ignore[arg-type]
            build_customer_histories(bad_df, {"A": 1})

    for bad_map in (None, [("A", 1)], {"A"}, "A"):
        with pytest.raises(TypeError, match="item_to_idx to be a dict"):
            # type: ignore[arg-type]
            build_customer_histories(valid_df, bad_map)

    for bad_key_map in ({1: 1}, {None: 1}):
        with pytest.raises(TypeError, match="Keys in item_to_idx must be str"):
            # type: ignore[arg-type]
            build_customer_histories(valid_df, bad_key_map)

    for bad_val_map in ({"A": True}, {"A": False}, {"A": "1"}, {"A": 1.5}, {"A": None}):
        with pytest.raises(TypeError, match="Values in item_to_idx must be int"):
            # type: ignore[arg-type]
            build_customer_histories(valid_df, bad_val_map)

    for non_pos_map in ({"A": PAD_UNK_IDX}, {"A": -1}):
        with pytest.raises(ValueError, match="reserved for padding/unk"):
            build_customer_histories(valid_df, non_pos_map)

    with pytest.raises(ValueError, match="Int64 max"):
        build_customer_histories(valid_df, {"A": INT64_MAX + 1})

    for bad_len in (True, False, 5.0, "5", None):
        with pytest.raises(TypeError, match="max_history_len must be an int"):
            # type: ignore[arg-type]
            build_customer_histories(
                valid_df, {"A": 1}, max_history_len=bad_len)

    for non_pos in (0, -1, -100):
        with pytest.raises(ValueError, match="max_history_len must be >= 1"):
            build_customer_histories(
                valid_df, {"A": 1}, max_history_len=non_pos)

    for col in ("customer_id", "invoice", "invoice_date", "country", "stock_code"):
        with pytest.raises(ValueError, match="Missing required columns"):
            build_customer_histories(valid_df.drop(col), {"A": 1})

    # Non-temporal invoice_date is rejected upfront.
    bad_date_dtype = valid_df.with_columns(
        pl.lit("2010-01-01").alias("invoice_date"))
    with pytest.raises(TypeError, match='Column "invoice_date" must have a Date or Datetime dtype'):
        build_customer_histories(bad_date_dtype, {"A": 1})

    # Null invoice or null invoice_date on known-customer rows are rejected to avoid corrupting chronology.
    null_inv = valid_df.with_columns(
        pl.lit(None, dtype=pl.Utf8).alias("invoice"))
    with pytest.raises(ValueError, match='Column "invoice" contains null values for customer histories'):
        build_customer_histories(null_inv, {"A": 1})

    null_dt = valid_df.with_columns(
        pl.lit(None, dtype=pl.Datetime).alias("invoice_date"))
    with pytest.raises(ValueError, match='Column "invoice_date" contains null values for customer histories'):
        build_customer_histories(null_dt, {"A": 1})

    # Non-numeric customer_id dtypes (including Boolean and strings) are rejected cleanly with TypeError.
    for bad_cid_expr in (pl.lit(True), pl.lit(False), pl.lit("abc"), pl.lit("123"), pl.lit(date(2010, 1, 1))):
        bad_cid_dtype_df = valid_df.with_columns(
            bad_cid_expr.alias("customer_id"))
        with pytest.raises(
            TypeError, match='Column "customer_id" must have an integer or float dtype for customer histories'
        ):
            build_customer_histories(bad_cid_dtype_df, {"A": 1})

    # Non-finite or fractional float customer_id values are rejected instead of silently truncated.
    for bad_cid in (float("nan"), float("inf"), float("-inf"), 100.5):
        bad_cid_df = valid_df.with_columns(
            pl.lit(bad_cid).alias("customer_id"))
        with pytest.raises(ValueError, match='Column "customer_id" contains non-finite or fractional float values'):
            build_customer_histories(bad_cid_df, {"A": 1})

    # Whole-valued floats or unsigned integers outside Int64 bounds raise ValueError cleanly.
    for overflow_cid in (
        pl.Series("customer_id", [1e30], dtype=pl.Float64),
        pl.Series("customer_id", [float(INT64_MAX + 1)], dtype=pl.Float64),
        pl.Series("customer_id", [INT64_MAX + 1], dtype=pl.UInt64),
    ):
        with pytest.raises(ValueError, match='Column "customer_id" contains values outside the Int64 range'):
            build_customer_histories(
                valid_df.with_columns(overflow_cid), {"A": 1})


# ---------------------------------------------------------------------------
# generate_ranking_dataset & helpers
# ---------------------------------------------------------------------------


def _make_invoice_histories(
    rows: list[tuple[int, datetime, str, list[int] | None, list[int]]],
) -> pl.DataFrame:
    """Create an invoice_histories DataFrame matching ``build_customer_histories`` output."""
    if not rows:
        return pl.DataFrame(
            schema={
                "customer_id": pl.Int64,
                "invoice": pl.Utf8,
                "invoice_date": pl.Datetime,
                "country": pl.Utf8,
                "basket_items": pl.List(pl.Int64),
                "history_item_indices": pl.List(pl.Int64),
            }
        )
    cids, dates, countries, baskets, histories = zip(*rows)
    return pl.DataFrame(
        {
            "customer_id": pl.Series(list(cids), dtype=pl.Int64),
            "invoice": [f"INV_{i}" for i in range(len(rows))],
            "invoice_date": list(dates),
            "country": list(countries),
            "basket_items": pl.Series(list(baskets), dtype=pl.List(pl.Int64)),
            "history_item_indices": pl.Series(list(histories), dtype=pl.List(pl.Int64)),
        }
    )


def test_generate_ranking_dataset_rejection_sampling_happy_path_and_determinism():
    # 20 items -> basket of 2 uses rejection sampling
    item_to_idx = {f"SKU_{i}": i for i in range(1, 21)}
    country_to_idx = {"France": 1, "United Kingdom": 2}
    invoice_histories = _make_invoice_histories(
        [
            (100, datetime(2010, 3, 15, 10, 0), "United Kingdom", [1, 2], [0]),
            (200, datetime(2010, 12, 20, 14, 0), "UnseenLand", [5], [3, 4]),
        ]
    )

    result_a = generate_ranking_dataset(
        invoice_histories, item_to_idx, country_to_idx, num_negatives=4, seed=42)
    result_b = generate_ranking_dataset(
        invoice_histories, item_to_idx, country_to_idx, num_negatives=4, seed=42)
    result_c = generate_ranking_dataset(
        invoice_histories, item_to_idx, country_to_idx, num_negatives=4, seed=99)

    assert result_a.equals(result_b)
    assert not result_a.equals(result_c)
    assert result_a.schema == RANKING_DATASET_SCHEMA
    # 3 positive items * (1 pos + 4 neg) = 15 rows
    assert result_a.height == 15

    # Inspect each positive + 4 negatives block.
    rows = result_a.to_dicts()
    catalog_values = set(item_to_idx.values())
    expected_blocks = [
        (100, 2, 3, [0], 1, {1, 2}),
        (100, 2, 3, [0], 2, {1, 2}),
        (200, PAD_UNK_IDX, 12, [3, 4], 5, {5}),
    ]
    for block_idx, (cid, cidx, month, hist, pos_item, basket_set) in enumerate(expected_blocks):
        block = rows[block_idx * 5: (block_idx + 1) * 5]
        assert block[0]["label"] == POSITIVE_LABEL
        assert block[0]["candidate_item_idx"] == pos_item
        neg_candidates = [r["candidate_item_idx"] for r in block[1:]]
        assert [r["label"] for r in block[1:]] == [NEGATIVE_LABEL] * 4
        assert len(set(neg_candidates)) == 4  # all distinct
        assert set(neg_candidates).issubset(catalog_values)
        assert set(neg_candidates).isdisjoint(basket_set)
        for r in block:
            assert r["customer_id"] == cid
            assert r["country_idx"] == cidx
            assert r["month"] == month
            assert r["history_item_indices"] == hist


def test_generate_ranking_dataset_pool_sampling_path_when_basket_exceeds_half_catalog():
    # Catalog size 6, basket size 4 (> 6 // 2 = 3) -> exercises pool sampling path at exact boundary (2 left).
    item_to_idx = {f"SKU_{i}": i for i in range(1, 7)}
    country_to_idx = {"UK": 1}
    invoice_histories = _make_invoice_histories(
        [(100, datetime(2010, 6, 1, 9, 0), "UK", [1, 2, 3, 4], [1])])

    result = generate_ranking_dataset(
        invoice_histories, item_to_idx, country_to_idx, num_negatives=2, seed=7)

    assert result.height == 4 * (1 + 2)
    neg_rows = result.filter(pl.col("label") == NEGATIVE_LABEL)
    # Only items 5 and 6 are outside the basket, so every positive must pair with {5, 6}.
    for i in range(4):
        pair = neg_rows["candidate_item_idx"].to_list()[i * 2: (i + 1) * 2]
        assert set(pair) == {5, 6}


def test_generate_ranking_dataset_handles_edge_cases_and_large_inputs():
    # Empty invoice_histories returns empty schema even with empty mappings.
    empty_hist = _make_invoice_histories([])
    empty_res = generate_ranking_dataset(
        empty_hist, {}, {}, num_negatives=4, seed=42)
    assert empty_res.height == 0
    assert empty_res.schema == RANKING_DATASET_SCHEMA

    # Empty basket_items produces 0 rows with valid schema.
    empty_basket = _make_invoice_histories(
        [(1, datetime(2010, 1, 1), "UK", [], [0])])
    empty_basket_res = generate_ranking_dataset(empty_basket, {"A": 1, "B": 2}, {
                                                "UK": 1}, num_negatives=1, seed=42)
    assert empty_basket_res.height == 0
    assert empty_basket_res.schema == RANKING_DATASET_SCHEMA

    # Basket containing unseen item (0), duplicate index values in item_to_idx, null country, all 12 months.
    dup_item_map = {"A": 1, "A_ALIAS": 1, "B": 2, "C": 3}
    months_hist = _make_invoice_histories(
        [(m, datetime(2010, m, 10, 12, 0), "UK" if m %
          2 else "Unknown", [PAD_UNK_IDX, 1], [0]) for m in range(1, 13)]
    )
    months_res = generate_ranking_dataset(months_hist, dup_item_map, {
                                          "UK": 1}, num_negatives=2, seed=1)
    assert set(months_res["month"].to_list()) == set(range(1, 13))
    assert months_res["month"].dtype == pl.Int8
    # Unseen positive item 0 appears as positive, never as negative (negatives come strictly from {2, 3}).
    neg_items = set(months_res.filter(pl.col("label") == NEGATIVE_LABEL)[
                    "candidate_item_idx"].to_list())
    assert neg_items == {2, 3}

    # Direct check of _sample_negatives on both pool and rejection paths.
    rng = random.Random(0)
    assert set(_sample_negatives([1, 2, 3, 4], {
               1, 2}, 2, rng, [3, 4])) == {3, 4}
    assert set(_sample_negatives([1, 2, 3, 4], {1, 2}, 2, rng, None)) == {3, 4}

    # Null country (both pl.Null and pl.Utf8 dtypes) maps to PAD_UNK_IDX and pl.Date invoice_date is supported.
    null_country_date = pl.DataFrame(
        {
            "customer_id": pl.Series([1], dtype=pl.Int64),
            "invoice_date": pl.Series([datetime(2010, 7, 4).date()], dtype=pl.Date),
            "country": [None],
            "basket_items": pl.Series([[1]], dtype=pl.List(pl.Int64)),
            "history_item_indices": pl.Series([[0]], dtype=pl.List(pl.Int64)),
        }
    )
    null_country_res = generate_ranking_dataset(
        null_country_date, {"A": 1, "B": 2}, {"UK": 1}, num_negatives=1, seed=42
    )
    assert null_country_res["country_idx"].to_list() == [
        PAD_UNK_IDX, PAD_UNK_IDX]
    assert null_country_res["month"].to_list() == [7, 7]

    # Narrow/unsigned in-range integer dtypes and timezone-aware Datetime normalize to RANKING_DATASET_SCHEMA.
    narrow_tz_hist = pl.DataFrame(
        {
            "customer_id": pl.Series([7], dtype=pl.UInt32),
            "invoice_date": pl.Series([datetime(2010, 8, 15, tzinfo=timezone.utc)]),
            "country": pl.Series(["UK"], dtype=pl.Categorical),
            "basket_items": pl.Series([[1]], dtype=pl.List(pl.UInt16)),
            "history_item_indices": pl.Series([[0]], dtype=pl.List(pl.Int32)),
        }
    )
    narrow_tz_res = generate_ranking_dataset(narrow_tz_hist, {"A": 1, "B": 2}, {
                                             "UK": 1}, num_negatives=1, seed=42)
    assert narrow_tz_res.schema == RANKING_DATASET_SCHEMA
    assert narrow_tz_res["month"].to_list() == [8, 8]
    assert narrow_tz_res["customer_id"].to_list() == [7, 7]

    # Large dataset scalability.
    catalog_map = {f"SKU_{i}": i for i in range(1, 501)}
    large_hist = _make_invoice_histories(
        [(i, datetime(2010, (i % 12) + 1, 1), "UK",
          [(i % 100) + 1, (i % 100) + 2], [0]) for i in range(500)]
    )
    large_res = generate_ranking_dataset(
        large_hist, catalog_map, {"UK": 1}, num_negatives=4, seed=42)
    assert large_res.height == 500 * 2 * 5
    assert large_res.filter(pl.col("label") == POSITIVE_LABEL).height == 1_000
    assert large_res.filter(pl.col("label") == NEGATIVE_LABEL).height == 4_000


def test_generate_ranking_dataset_rejects_invalid_inputs_and_small_catalog():
    valid_hist = _make_invoice_histories(
        [(1, datetime(2010, 1, 1), "UK", [1], [0])])
    valid_items = {"A": 1, "B": 2, "C": 3}
    valid_countries = {"UK": 1}

    for bad_df in (None, {"customer_id": [1]}, pd.DataFrame({"customer_id": [1]}), valid_hist.lazy()):
        with pytest.raises(TypeError, match="polars.DataFrame"):
            # type: ignore[arg-type]
            generate_ranking_dataset(
                bad_df, valid_items, valid_countries, num_negatives=1)

    for bad_map in (None, [("A", 1)], "bad"):
        with pytest.raises(TypeError, match="item_to_idx to be a dict"):
            # type: ignore[arg-type]
            generate_ranking_dataset(
                valid_hist, bad_map, valid_countries, num_negatives=1)
        with pytest.raises(TypeError, match="country_to_idx to be a dict"):
            # type: ignore[arg-type]
            generate_ranking_dataset(
                valid_hist, valid_items, bad_map, num_negatives=1)

    # Hand-crafted mappings with PAD_UNK_IDX (0), negative indices, bools, or non-int/non-str entries are rejected.
    with pytest.raises(ValueError, match="reserved for padding/unk"):
        generate_ranking_dataset(
            valid_hist, {"A": 1, "BAD": PAD_UNK_IDX}, valid_countries, num_negatives=1)
    with pytest.raises(ValueError, match="reserved for padding/unk"):
        generate_ranking_dataset(
            valid_hist, {"A": 1, "NEG": -5}, valid_countries, num_negatives=1)
    with pytest.raises(ValueError, match="reserved for padding/unk"):
        generate_ranking_dataset(valid_hist, valid_items, {
                                 "UK": PAD_UNK_IDX}, num_negatives=1)
    with pytest.raises(ValueError, match="Int64 max"):
        generate_ranking_dataset(
            valid_hist, {"A": 1, "BIG": INT64_MAX + 1}, valid_countries, num_negatives=1)
    with pytest.raises(ValueError, match="Int64 max"):
        generate_ranking_dataset(valid_hist, valid_items, {
                                 "UK": INT64_MAX + 1}, num_negatives=1)
    with pytest.raises(TypeError, match="Values in item_to_idx must be int"):
        generate_ranking_dataset(valid_hist, {
                                 # type: ignore[dict-item]
                                 "A": 1, "B": True}, valid_countries, num_negatives=1)
    with pytest.raises(TypeError, match="Values in item_to_idx must be int"):
        generate_ranking_dataset(valid_hist, {
                                 # type: ignore[dict-item]
                                 "A": 1, "B": "2"}, valid_countries, num_negatives=1)
    with pytest.raises(TypeError, match="Keys in country_to_idx must be str"):
        generate_ranking_dataset(valid_hist, valid_items, {
                                 # type: ignore[dict-item]
                                 1: 1}, num_negatives=1)

    for bad_neg in (True, False, 2.5, "2", None):
        with pytest.raises(TypeError, match="num_negatives must be an int"):
            # type: ignore[arg-type]
            generate_ranking_dataset(
                valid_hist, valid_items, valid_countries, num_negatives=bad_neg)

    for non_pos in (0, -1, -10):
        with pytest.raises(ValueError, match="num_negatives must be >= 1"):
            generate_ranking_dataset(
                valid_hist, valid_items, valid_countries, num_negatives=non_pos)

    for bad_seed in (True, False, 42.0, "42", None):
        with pytest.raises(TypeError, match="seed must be an int"):
            generate_ranking_dataset(valid_hist, valid_items, valid_countries,
                                     # type: ignore[arg-type]
                                     num_negatives=1, seed=bad_seed)

    for col in ("customer_id", "invoice_date", "country", "basket_items", "history_item_indices"):
        with pytest.raises(ValueError, match="Missing required columns"):
            generate_ranking_dataset(valid_hist.drop(
                col), valid_items, valid_countries, num_negatives=1)

    # Catalog smaller than num_negatives.
    with pytest.raises(ValueError, match="Item catalog size"):
        generate_ranking_dataset(
            valid_hist, {"A": 1, "B": 2}, valid_countries, num_negatives=3)

    with pytest.raises(ValueError, match="Item catalog size"):
        generate_ranking_dataset(
            valid_hist, {}, valid_countries, num_negatives=1)

    # Catalog >= num_negatives, but basket covers too many items leaving fewer than num_negatives.
    big_basket_hist = _make_invoice_histories(
        [(42, datetime(2010, 1, 1), "UK", [1, 2], [0])])
    with pytest.raises(ValueError, match="Not enough non-basket items .* customer 42"):
        generate_ranking_dataset(
            big_basket_hist, valid_items, valid_countries, num_negatives=2)

    # Null values in required columns (customer_id, invoice_date, basket_items, history_item_indices).
    null_basket = _make_invoice_histories(
        [(7, datetime(2010, 1, 1), "UK", None, [0])])
    with pytest.raises(ValueError, match='Column "basket_items" contains null values for ranking dataset'):
        generate_ranking_dataset(
            null_basket, valid_items, valid_countries, num_negatives=1)

    null_cid = valid_hist.with_columns(
        pl.lit(None, dtype=pl.Int64).alias("customer_id"))
    with pytest.raises(ValueError, match='Column "customer_id" contains null values for ranking dataset'):
        generate_ranking_dataset(
            null_cid, valid_items, valid_countries, num_negatives=1)

    null_date = valid_hist.with_columns(
        pl.lit(None, dtype=pl.Datetime).alias("invoice_date"))
    with pytest.raises(ValueError, match='Column "invoice_date" contains null values for ranking dataset'):
        generate_ranking_dataset(
            null_date, valid_items, valid_countries, num_negatives=1)

    null_hist = valid_hist.with_columns(
        pl.lit(None, dtype=pl.List(pl.Int64)).alias("history_item_indices"))
    with pytest.raises(ValueError, match='Column "history_item_indices" contains null values for ranking dataset'):
        generate_ranking_dataset(
            null_hist, valid_items, valid_countries, num_negatives=1)

    # Inner nulls inside list columns are rejected so null candidate or history tokens cannot leak to PyTorch.
    inner_null_basket = valid_hist.with_columns(
        pl.Series("basket_items", [[1, None]], dtype=pl.List(pl.Int64)))
    with pytest.raises(ValueError, match='Column "basket_items" contains null elements for ranking dataset'):
        generate_ranking_dataset(
            inner_null_basket, valid_items, valid_countries, num_negatives=1)

    inner_null_hist = valid_hist.with_columns(
        pl.Series("history_item_indices", [[0, None]], dtype=pl.List(pl.Int64)))
    with pytest.raises(ValueError, match='Column "history_item_indices" contains null elements for ranking dataset'):
        generate_ranking_dataset(
            inner_null_hist, valid_items, valid_countries, num_negatives=1)

    # Negative item indices in basket_items / history_item_indices are rejected so PyTorch embeddings never fail.
    neg_basket = valid_hist.with_columns(
        pl.Series("basket_items", [[-1]], dtype=pl.List(pl.Int64)))
    with pytest.raises(ValueError, match='Column "basket_items" contains negative item indices for ranking dataset'):
        generate_ranking_dataset(
            neg_basket, valid_items, valid_countries, num_negatives=1)

    neg_hist = valid_hist.with_columns(
        pl.Series("history_item_indices", [[-5]], dtype=pl.List(pl.Int64)))
    with pytest.raises(
        ValueError, match='Column "history_item_indices" contains negative item indices for ranking dataset'
    ):
        generate_ranking_dataset(
            neg_hist, valid_items, valid_countries, num_negatives=1)

    # Unsigned integer values overflowing Int64 bounds raise ValueError upfront.
    for overflow_series in (
        pl.Series("customer_id", [INT64_MAX + 1], dtype=pl.UInt64),
        pl.Series("basket_items", [[INT64_MAX + 1]], dtype=pl.List(pl.UInt64)),
        pl.Series("history_item_indices", [
                  [INT64_MAX + 1]], dtype=pl.List(pl.UInt64)),
    ):
        with pytest.raises(ValueError, match="outside the Int64 range for ranking dataset"):
            generate_ranking_dataset(
                valid_hist.with_columns(overflow_series), valid_items, valid_countries, num_negatives=1
            )

    # Non-temporal invoice_date is rejected upfront.
    for bad_date_col in (pl.lit("2010-01-01"), pl.lit(20100101)):
        bad_date_hist = valid_hist.with_columns(
            bad_date_col.alias("invoice_date"))
        with pytest.raises(TypeError, match='Column "invoice_date" must have a Date or Datetime dtype'):
            generate_ranking_dataset(
                bad_date_hist, valid_items, valid_countries, num_negatives=1)

    # Non-List or non-integer-List dtypes for basket_items / history_item_indices are rejected upfront.
    empty_hist = _make_invoice_histories([])
    for list_col in ("basket_items", "history_item_indices"):
        for bad_series in (
            pl.Series(list_col, [1], dtype=pl.Int64),
            pl.Series(list_col, ["[1]"], dtype=pl.Utf8),
            pl.Series(list_col, [["1"]], dtype=pl.List(pl.Utf8)),
            pl.Series(list_col, [[1.5]], dtype=pl.List(pl.Float64)),
            pl.Series(list_col, [[True]], dtype=pl.List(pl.Boolean)),
            pl.Series(list_col, [[]], dtype=pl.List(pl.Null)),
        ):
            bad_list_df = valid_hist.with_columns(bad_series)
            with pytest.raises(
                TypeError, match=f'Column "{list_col}" must have a List of integer dtype for ranking dataset'
            ):
                generate_ranking_dataset(
                    bad_list_df, valid_items, valid_countries, num_negatives=1)

        bad_empty_list_df = empty_hist.with_columns(
            pl.Series(list_col, [], dtype=pl.Int64))
        with pytest.raises(
            TypeError, match=f'Column "{list_col}" must have a List of integer dtype for ranking dataset'
        ):
            generate_ranking_dataset(
                bad_empty_list_df, valid_items, valid_countries, num_negatives=1)

    # Non-integer customer_id dtypes (including Boolean, Utf8, Float64) are rejected upfront.
    for bad_cid_series in (
        pl.Series("customer_id", [True], dtype=pl.Boolean),
        pl.Series("customer_id", ["100"], dtype=pl.Utf8),
        pl.Series("customer_id", [100.5], dtype=pl.Float64),
    ):
        with pytest.raises(TypeError, match='Column "customer_id" must have an integer dtype for ranking dataset'):
            generate_ranking_dataset(
                valid_hist.with_columns(bad_cid_series), valid_items, valid_countries, num_negatives=1
            )

    bad_empty_cid_df = empty_hist.with_columns(
        pl.Series("customer_id", [], dtype=pl.Boolean))
    with pytest.raises(TypeError, match='Column "customer_id" must have an integer dtype for ranking dataset'):
        generate_ranking_dataset(
            bad_empty_cid_df, valid_items, valid_countries, num_negatives=1)


def test_main_runs_end_to_end_without_temporal_leakage_and_is_reproducible():
    df = _make_end_to_end_df()

    result_a = main(df=df, train_fraction=0.7,
                    max_history_len=2, num_negatives=2, seed=42)
    result_b = main(df=df, train_fraction=0.7,
                    max_history_len=2, num_negatives=2, seed=42)

    expected_keys = {"train_ranking", "test_ranking",
                     "popularity", "mappings", "customer_histories"}
    assert set(result_a.keys()) == expected_keys
    assert result_a["train_ranking"].equals(result_b["train_ranking"])
    assert result_a["test_ranking"].equals(result_b["test_ranking"])
    assert result_a["popularity"].equals(result_b["popularity"])
    assert result_a["mappings"] == result_b["mappings"]
    assert result_a["customer_histories"].equals(
        result_b["customer_histories"])

    # No temporal leakage into mappings or popularity: test-only "SKU_NEW" and "Spain" must be absent.
    item_to_idx = result_a["mappings"]["item_to_idx"]
    country_to_idx = result_a["mappings"]["country_to_idx"]
    assert "SKU_NEW" not in item_to_idx
    assert "Spain" not in country_to_idx
    assert "SKU_NEW" not in set(result_a["popularity"]["stock_code"].to_list())
    assert "Spain" not in set(result_a["popularity"]["country"].to_list())
    # Anonymous training transactions still contribute to popularity & mappings.
    assert "SKU_F" in item_to_idx
    assert GLOBAL_COUNTRY_KEY in set(
        result_a["popularity"]["country"].to_list())

    # Returning customer 100 in test_ranking retains strictly prior training history (capped at max_history_len=2).
    # Customer 100 train purchases: INV01 [SKU_A, SKU_B], INV02 [SKU_C] -> last 2 items are [SKU_B, SKU_C].
    test_c100_pos = result_a["test_ranking"].filter(
        (pl.col("customer_id") == 100) & (pl.col("label") == POSITIVE_LABEL)
    )
    assert test_c100_pos.height == 1
    assert test_c100_pos["candidate_item_idx"].to_list() == [
        item_to_idx["SKU_D"]]
    assert test_c100_pos["history_item_indices"].to_list(
    ) == [[item_to_idx["SKU_B"], item_to_idx["SKU_C"]]]

    # First-time test customer 400: INV09 has unseen SKU_NEW (0) & unseen Spain (0) & cold-start history [0].
    # INV10 then sees [0] (the unseen item from INV09) in its history.
    test_c400_pos = result_a["test_ranking"].filter(
        (pl.col("customer_id") == 400) & (pl.col("label") == POSITIVE_LABEL)
    )
    assert test_c400_pos.height == 2
    assert test_c400_pos["country_idx"].to_list() == [PAD_UNK_IDX, PAD_UNK_IDX]
    assert test_c400_pos["candidate_item_idx"].to_list() == [
        PAD_UNK_IDX, item_to_idx["SKU_A"]]
    assert test_c400_pos["history_item_indices"].to_list() == [
        [PAD_UNK_IDX], [PAD_UNK_IDX]]

    # Latest customer histories for online serving include test purchases truncated to max_history_len=2.
    latest_map = {row["customer_id"]: row["history_item_indices"]
                  for row in result_a["customer_histories"].to_dicts()}
    assert latest_map[100] == [item_to_idx["SKU_C"], item_to_idx["SKU_D"]]
    assert latest_map[400] == [PAD_UNK_IDX, item_to_idx["SKU_A"]]
    assert None not in latest_map


def test_main_loads_data_via_data_module_when_df_is_none():
    df = _make_end_to_end_df()

    with mock.patch("retail_ranker.features.load_cleaned_data", return_value=df) as mock_load:
        result = main(train_fraction=0.7, num_negatives=2, seed=42)

    mock_load.assert_called_once_with()
    assert result["train_ranking"].height > 0
    assert result["test_ranking"].height > 0


def test_main_persists_serving_artifacts_to_path_and_str_and_is_idempotent(tmp_path: Path):
    df = _make_end_to_end_df()
    nested_dir = tmp_path / "artifacts" / "v1"

    result = main(df=df, train_fraction=0.7, num_negatives=2,
                  seed=42, artifacts_dir=nested_dir)

    popularity_file = nested_dir / POPULARITY_ARTIFACT_FILENAME
    mappings_file = nested_dir / MAPPINGS_ARTIFACT_FILENAME
    histories_file = nested_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME

    assert popularity_file.is_file()
    assert mappings_file.is_file()
    assert histories_file.is_file()

    assert pl.read_parquet(popularity_file).equals(result["popularity"])
    assert json.loads(mappings_file.read_text(
        encoding="utf-8")) == result["mappings"]
    assert pl.read_parquet(histories_file).equals(result["customer_histories"])

    # Also accepts str path and cleanly overwrites existing artifacts.
    result_again = main(df=df, train_fraction=0.7,
                        num_negatives=2, seed=42, artifacts_dir=str(nested_dir))
    assert pl.read_parquet(histories_file).equals(
        result_again["customer_histories"])


def test_main_handles_all_anonymous_dataset_and_anonymous_only_test_split():
    # All rows anonymous: popularity & mappings populate, ranking & histories are empty with valid schemas.
    all_anon = _make_transactions(
        [
            (None, "INV1", datetime(2010, 1, 1), "UK", "A"),
            (None, "INV2", datetime(2010, 2, 1), "UK", "B"),
            (None, "INV3", datetime(2010, 3, 1), "France", "C"),
        ]
    )
    res_anon = main(df=all_anon, train_fraction=0.5, num_negatives=1, seed=42)
    assert res_anon["popularity"].height > 0
    assert len(res_anon["mappings"]["item_to_idx"]) > 0
    assert res_anon["train_ranking"].height == 0
    assert res_anon["test_ranking"].height == 0
    assert res_anon["train_ranking"].schema == RANKING_DATASET_SCHEMA
    assert res_anon["test_ranking"].schema == RANKING_DATASET_SCHEMA
    assert res_anon["customer_histories"].height == 0

    # Known customers in train, only anonymous rows in test.
    anon_test = _make_transactions(
        [
            (10, "INV1", datetime(2010, 1, 1), "UK", "A"),
            (20, "INV2", datetime(2010, 2, 1), "UK", "B"),
            (30, "INV3", datetime(2010, 3, 1), "UK", "C"),
            (None, "INV4", datetime(2010, 4, 1), "UK", "D"),
        ]
    )
    res_anon_test = main(df=anon_test, train_fraction=0.9,
                         num_negatives=1, seed=42)
    assert res_anon_test["train_ranking"].height == 3 * (1 + 1)
    assert res_anon_test["test_ranking"].height == 0
    assert res_anon_test["test_ranking"].schema == RANKING_DATASET_SCHEMA


def test_main_keeps_multi_timestamp_invoice_consistent_between_split_and_ranking():
    # Invoice INV2 has two timestamps (10:00 and 10:05). All lines of INV2 must stay in the same split
    # so mappings, popularity, and train_ranking/test_ranking never diverge or leak unseen items into train.
    df = _make_transactions(
        [
            (99, "INV0", datetime(2010, 1, 1, 9, 0), "UK", "Z"),
            (100, "INV1", datetime(2010, 1, 1, 10, 0), "UK", "A"),
            (100, "INV2", datetime(2010, 1, 2, 10, 0), "UK", "B"),
            (100, "INV2", datetime(2010, 1, 2, 10, 5), "UK", "C"),
            (200, "INV3", datetime(2010, 1, 3, 10, 0), "UK", "D"),
            (300, "INV4", datetime(2010, 1, 4, 10, 0), "UK", "E"),
        ]
    )

    # At frac=0.5, INV2 lands wholly in test_df: neither "B" nor "C" appears in train mappings or train_ranking.
    res_test_side = main(df=df, train_fraction=0.5,
                         max_history_len=5, num_negatives=1, seed=42)
    train_items_05 = res_test_side["mappings"]["item_to_idx"]
    assert set(train_items_05.keys()) == {"Z", "A"}
    train_pos_05 = (
        res_test_side["train_ranking"].filter(pl.col("label") == POSITIVE_LABEL)[
            "candidate_item_idx"].to_list()
    )
    assert PAD_UNK_IDX not in train_pos_05
    assert set(train_pos_05) == set(train_items_05.values())

    # At frac=0.7, INV2 lands wholly in train_df: both "B" and "C" appear in train mappings and train_ranking.
    res_train_side = main(df=df, train_fraction=0.7,
                          max_history_len=5, num_negatives=1, seed=42)
    train_items_07 = res_train_side["mappings"]["item_to_idx"]
    assert set(train_items_07.keys()) == {"Z", "A", "B", "C"}
    train_pos_07 = (
        res_train_side["train_ranking"].filter(pl.col("label") == POSITIVE_LABEL)[
            "candidate_item_idx"].to_list()
    )
    test_pos_07 = (
        res_train_side["test_ranking"].filter(pl.col("label") == POSITIVE_LABEL)[
            "candidate_item_idx"].to_list()
    )
    assert PAD_UNK_IDX not in train_pos_07
    assert set(train_pos_07) == set(train_items_07.values())
    assert len(train_pos_07) == 4 and len(test_pos_07) == 2


def test_main_and_save_artifacts_reject_invalid_inputs_and_propagate_errors(tmp_path: Path):
    df = _make_end_to_end_df()

    # Invalid hyperparameters and artifacts_dir fail fast BEFORE loading cleaned data from disk.
    with mock.patch("retail_ranker.features.load_cleaned_data") as mock_load:
        for bad_fraction in (True, False, "0.8", None, [0.8]):
            with pytest.raises(TypeError, match="train_fraction must be a float"):
                main(train_fraction=bad_fraction)  # type: ignore[arg-type]
        for out_of_range_fraction in (0.0, 1.0, -0.1, 1.5, 0, 1, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="train_fraction must be in"):
                main(train_fraction=out_of_range_fraction)
        with pytest.raises(ValueError, match="max_history_len must be >= 1"):
            main(max_history_len=0)
        with pytest.raises(ValueError, match="num_negatives must be >= 1"):
            main(num_negatives=0)
        with pytest.raises(TypeError, match="seed must be an int"):
            main(seed="42")  # type: ignore[arg-type]
        for bad_dir in (123, ["artifacts"]):
            with pytest.raises(TypeError, match="artifacts_dir must be a str or Path"):
                main(artifacts_dir=bad_dir)  # type: ignore[arg-type]
        for blank_dir in ("", "   ", Path("   ")):
            with pytest.raises(ValueError, match="artifacts_dir cannot be empty or whitespace"):
                main(artifacts_dir=blank_dir)
        mock_load.assert_not_called()

    # Propagates data-loading errors when df=None.
    with mock.patch("retail_ranker.features.load_cleaned_data", side_effect=FileNotFoundError("no parquet")):
        with pytest.raises(FileNotFoundError, match="no parquet"):
            main()

    # Single-timestamp df produces empty train_df -> fails downstream at popularity baseline.
    same_ts = _make_transactions(
        [(1, "INV1", datetime(2010, 1, 1), "UK", "A"),
         (2, "INV2", datetime(2010, 1, 1), "UK", "B")]
    )
    with pytest.raises(ValueError, match="Input training DataFrame is empty"):
        main(df=same_ts, num_negatives=1)

    existing_file = tmp_path / "not_a_dir.txt"
    existing_file.write_text("file content", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        main(df=df, train_fraction=0.7, num_negatives=2,
             artifacts_dir=existing_file)

    # Propagates filesystem permission errors when persisting artifacts.
    with mock.patch.object(Path, "mkdir", side_effect=PermissionError("read-only filesystem")):
        with pytest.raises(PermissionError, match="read-only filesystem"):
            main(df=df, train_fraction=0.7, num_negatives=2,
                 artifacts_dir=tmp_path / "ro")

    # Direct check of _save_serving_artifacts guard.
    with pytest.raises(TypeError, match="artifacts_dir must be a str or Path"):
        _save_serving_artifacts(
            999,  # type: ignore[arg-type]
            pl.DataFrame(),
            {"item_to_idx": {}, "country_to_idx": {}},
            pl.DataFrame(),
        )
