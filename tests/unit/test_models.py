"""Unit tests for ``src/retail_ranker/models.py``.

Covers DCNConfig validation, tensor index bounds checking, Polars-to-tensor
conversion and vectorized history padding/truncation, PopularityRanker scoring
and ranking with global fallback, CrossLayer residual crossing math, DCNRanker
(both masked mean pooling and scaled dot-product target attention, cold-start
NaN safety, candidate-pool equivalence with ``forward``, and ``predict_proba``
mode restoration), and ``save_model_artifact`` / ``load_model_artifact``
checkpoint serialization and malformed-payload rejection.

Dependencies:
    - ``pytest``, ``numpy``, ``polars``, ``torch``, ``dataclasses``,
      ``pathlib``, ``math``, ``pickle``, and ``unittest.mock``.
"""

from dataclasses import asdict
import math
from pathlib import Path
import pickle
from unittest import mock

import numpy as np
import polars as pl
import pytest
import torch

from retail_ranker.features import GLOBAL_COUNTRY_KEY
from retail_ranker.models import (
    HISTORY_AGGREGATION_MEAN,
    HISTORY_AGGREGATION_TARGET_ATTENTION,
    UNSPECIFIED_COUNTRY,
    CrossLayer,
    DCNConfig,
    DCNRanker,
    PopularityRanker,
    load_model_artifact,
    pad_histories_to_tensor,
    save_model_artifact,
    series_to_tensor,
    validate_dcn_config,
    validate_tensor_index_bounds,
)
from retail_ranker.validation import NUM_MONTHS, PAD_UNK_IDX


def _make_small_config(
    *,
    num_items: int = 8,
    num_countries: int = 3,
    item_emb_dim: int = 4,
    country_emb_dim: int = 2,
    month_emb_dim: int = 2,
    num_cross_layers: int = 2,
    mlp_hidden_dims: tuple[int, ...] = (6, 4),
    dropout: float = 0.0,
    history_aggregation: str = HISTORY_AGGREGATION_TARGET_ATTENTION,
) -> DCNConfig:
    """Build a compact DCNConfig for fast, deterministic CPU unit tests."""
    return DCNConfig(
        num_items=num_items,
        num_countries=num_countries,
        item_emb_dim=item_emb_dim,
        country_emb_dim=country_emb_dim,
        month_emb_dim=month_emb_dim,
        num_cross_layers=num_cross_layers,
        mlp_hidden_dims=mlp_hidden_dims,
        dropout=dropout,
        history_aggregation=history_aggregation,
    )


def _make_popularity_df() -> pl.DataFrame:
    """Create a multi-country popularity table including GLOBAL_COUNTRY_KEY and UNSPECIFIED_COUNTRY."""
    return pl.DataFrame(
        {
            "country": [
                "United Kingdom",
                "United Kingdom",
                "France",
                UNSPECIFIED_COUNTRY,
                GLOBAL_COUNTRY_KEY,
                GLOBAL_COUNTRY_KEY,
                GLOBAL_COUNTRY_KEY,
            ],
            "stock_code": ["SKU_A", "SKU_B", "SKU_B", "SKU_A", "SKU_A", "SKU_B", "SKU_C"],
            # Distinct score for UNSPECIFIED_COUNTRY (0.99) verifies it still falls back to GLOBAL_COUNTRY_KEY.
            "popularity_score": [1.0, 0.4, 1.0, 0.99, 0.5, 1.0, 0.25],
        }
    )


# ---------------------------------------------------------------------------
# DCNConfig & validate_dcn_config
# ---------------------------------------------------------------------------


def test_validate_dcn_config_rejects_invalid_types_and_bounds():
    for bad_cfg in (None, {"num_items": 5, "num_countries": 2}, "DCNConfig"):
        with pytest.raises(TypeError, match="Expected a DCNConfig"):
            validate_dcn_config(bad_cfg)  # type: ignore[arg-type]

    for field_name in (
        "num_items",
        "num_countries",
        "item_emb_dim",
        "country_emb_dim",
        "month_emb_dim",
        "num_cross_layers",
    ):
        with pytest.raises(ValueError, match=f"{field_name} must be >= 1"):
            validate_dcn_config(_make_small_config(**{field_name: 0}))
        with pytest.raises(TypeError, match=f"{field_name} must be an int"):
            validate_dcn_config(_make_small_config(**{field_name: True}))  # type: ignore[arg-type]

    for bad_dims in ("64", b"64", 64, None, {32, 16}):
        with pytest.raises(TypeError, match="mlp_hidden_dims must be a sequence of ints"):
            validate_dcn_config(_make_small_config(mlp_hidden_dims=bad_dims))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="mlp_hidden_dims must contain at least one hidden layer width"):
        validate_dcn_config(_make_small_config(mlp_hidden_dims=()))

    for bad_elem in (0, -8):
        with pytest.raises(ValueError, match="mlp_hidden_dims element must be >= 1"):
            validate_dcn_config(_make_small_config(mlp_hidden_dims=(16, bad_elem)))

    with pytest.raises(TypeError, match="mlp_hidden_dims element must be an int"):
        validate_dcn_config(_make_small_config(mlp_hidden_dims=(16, True)))

    for bad_dropout in (True, "0.2", None):
        with pytest.raises(TypeError, match="dropout must be a real number"):
            validate_dcn_config(_make_small_config(dropout=bad_dropout))  # type: ignore[arg-type]

    for oob_dropout in (-0.01, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            validate_dcn_config(_make_small_config(dropout=oob_dropout))

    with pytest.raises(TypeError, match="history_aggregation must be a str"):
        validate_dcn_config(_make_small_config(history_aggregation=123))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="history_aggregation must be one of"):
        validate_dcn_config(_make_small_config(history_aggregation="sum"))


# ---------------------------------------------------------------------------
# validate_tensor_index_bounds, series_to_tensor, pad_histories_to_tensor
# ---------------------------------------------------------------------------


def test_validate_tensor_index_bounds_accepts_in_bounds_and_rejects_overflows():
    config = _make_small_config(num_items=5, num_countries=3)
    cand = torch.tensor([0, 1, 5], dtype=torch.long)
    hist = torch.tensor([[0, 5], [1, 2], [0, 0]], dtype=torch.long)
    country = torch.tensor([0, 2, 3], dtype=torch.long)

    validate_tensor_index_bounds(cand, hist, country, config, "unit test")

    with pytest.raises(ValueError, match="candidate_item_idx \\(6\\) exceeds config.num_items \\(5\\) for unit test"):
        validate_tensor_index_bounds(torch.tensor([1, 6]), hist, country, config, "unit test")

    with pytest.raises(
        ValueError, match="history_item_indices value \\(7\\) exceeds config.num_items \\(5\\) for unit test"
    ):
        validate_tensor_index_bounds(cand, torch.tensor([[0, 7]]), country, config, "unit test")

    with pytest.raises(ValueError, match="country_idx \\(4\\) exceeds config.num_countries \\(3\\) for unit test"):
        validate_tensor_index_bounds(cand, hist, torch.tensor([1, 4]), config, "unit test")

    # Empty tensors are vacuously valid and must not raise reduction errors.
    validate_tensor_index_bounds(
        torch.empty((0,), dtype=torch.long),
        torch.empty((0, 2), dtype=torch.long),
        torch.empty((0,), dtype=torch.long),
        config,
        "unit test",
    )

    # Negative indices are rejected across all three index tensors.
    with pytest.raises(ValueError, match="candidate_item_idx \\(-1\\) must be >= 0 for unit test"):
        validate_tensor_index_bounds(torch.tensor([-1, 2]), hist, country, config, "unit test")

    with pytest.raises(ValueError, match="history_item_indices value \\(-2\\) must be >= 0 for unit test"):
        validate_tensor_index_bounds(cand, torch.tensor([[1, -2]]), country, config, "unit test")

    with pytest.raises(ValueError, match="country_idx \\(-1\\) must be >= 0 for unit test"):
        validate_tensor_index_bounds(cand, hist, torch.tensor([-1, 1]), config, "unit test")


def test_series_to_tensor_handles_dtype_conversion_read_only_buffers_and_empty_series():
    int64_series = pl.Series("x", [1, 2, 3], dtype=pl.Int64)
    t_long = series_to_tensor(int64_series, np.dtype(np.int64), torch.long)
    assert t_long.dtype == torch.long
    assert t_long.is_contiguous()
    assert t_long.tolist() == [1, 2, 3]
    # Returned tensor must be backed by a writable buffer without mutating the source Series.
    t_long[0] = 99
    assert t_long.tolist() == [99, 2, 3]
    assert int64_series.to_list() == [1, 2, 3]

    # Different source dtype forces copy/conversion path.
    int8_series = pl.Series("label", [0, 1, 1], dtype=pl.Int8)
    t_float = series_to_tensor(int8_series, np.dtype(np.float32), torch.float32)
    assert t_float.dtype == torch.float32
    assert t_float.tolist() == [0.0, 1.0, 1.0]

    # Empty series returns empty tensor with requested dtype.
    empty_series = pl.Series("empty", [], dtype=pl.Int64)
    t_empty = series_to_tensor(empty_series, np.dtype(np.int64), torch.long)
    assert t_empty.shape == (0,)
    assert t_empty.dtype == torch.long


def test_pad_histories_to_tensor_right_pads_truncates_to_tail_and_scales():
    df = pl.DataFrame(
        {
            "history_item_indices": pl.Series(
                [
                    [],  # empty list -> right-padded with 0s
                    [PAD_UNK_IDX],  # cold-start single 0 -> right-padded with 0s
                    [1, 2],  # shorter than max_history_len -> right-padded
                    [3, 4, 5],  # exact length -> preserved
                    [1, 2, 3, 4, 5],  # longer -> keeps most recent tail [3, 4, 5]
                ],
                dtype=pl.List(pl.Int32),  # non-Int64 inner dtype also cast cleanly
            )
        }
    )

    tensor = pad_histories_to_tensor(df, max_history_len=3)
    assert tensor.dtype == torch.long
    assert tensor.shape == (5, 3)
    assert tensor.tolist() == [
        [0, 0, 0],
        [0, 0, 0],
        [1, 2, 0],
        [3, 4, 5],
        [3, 4, 5],
    ]

    # Boundary: max_history_len = 1 keeps only the most recent token.
    tensor_1 = pad_histories_to_tensor(df, max_history_len=1)
    assert tensor_1.shape == (5, 1)
    assert tensor_1.tolist() == [[0], [0], [2], [5], [5]]

    # Large batch vectorized verification.
    n_rows = 5_000
    large_df = pl.DataFrame({"history_item_indices": [[i % 50 + 1, (i + 1) % 50 + 1] for i in range(n_rows)]})
    large_tensor = pad_histories_to_tensor(large_df, max_history_len=4)
    assert large_tensor.shape == (n_rows, 4)
    assert (large_tensor[:, 2:] == PAD_UNK_IDX).all()


# ---------------------------------------------------------------------------
# PopularityRanker
# ---------------------------------------------------------------------------


def test_popularity_ranker_scores_and_ranks_with_country_and_global_fallback():
    ranker = PopularityRanker(_make_popularity_df())

    # Known country uses its own table; unseen item in known country gets 0.0 (not global).
    assert ranker.score_candidates("United Kingdom", ["SKU_A", "SKU_B", "SKU_C", "UNKNOWN"]) == [1.0, 0.4, 0.0, 0.0]
    assert ranker.score_candidates("France", ["SKU_A", "SKU_B"]) == [0.0, 1.0]

    # None, "Unspecified", and unseen countries fall back to GLOBAL_COUNTRY_KEY.
    for fallback_country in (None, UNSPECIFIED_COUNTRY, "Spain"):
        assert ranker.score_candidates(fallback_country, ["SKU_A", "SKU_B", "SKU_C", "UNKNOWN"]) == [
            0.5,
            1.0,
            0.25,
            0.0,
        ]

    # Empty candidates and duplicates.
    assert ranker.score_candidates("United Kingdom", []) == []
    assert ranker.rank_candidates("United Kingdom", []) == []
    assert ranker.score_candidates("United Kingdom", ["SKU_A", "SKU_A"]) == [1.0, 1.0]

    # rank_candidates sorts descending and preserves input order on ties (stable sort).
    ranked = ranker.rank_candidates("United Kingdom", ["UNKNOWN_1", "SKU_B", "UNKNOWN_2", "SKU_A"])
    assert ranked == [("SKU_A", 1.0), ("SKU_B", 0.4), ("UNKNOWN_1", 0.0), ("UNKNOWN_2", 0.0)]

    # Table without GLOBAL_COUNTRY_KEY returns 0.0 for fallback countries.
    no_global = pl.DataFrame({"country": ["UK"], "stock_code": ["SKU_A"], "popularity_score": [1]})
    ranker_no_global = PopularityRanker(no_global)
    assert ranker_no_global.score_candidates("UK", ["SKU_A"]) == [1.0]
    assert ranker_no_global.score_candidates("France", ["SKU_A"]) == [0.0]

    # Duplicate (country, stock_code) rows overwrite with the latest score.
    dup_df = pl.DataFrame({"country": ["UK", "UK"], "stock_code": ["SKU_A", "SKU_A"], "popularity_score": [0.2, 0.8]})
    assert PopularityRanker(dup_df).score_candidates("UK", ["SKU_A"]) == [0.8]


def test_popularity_ranker_rejects_invalid_inputs():
    with pytest.raises(TypeError, match="polars.DataFrame for popularity ranker"):
        PopularityRanker(None)  # type: ignore[arg-type]

    valid = _make_popularity_df()
    with pytest.raises(ValueError, match="Input DataFrame is empty for popularity ranker"):
        PopularityRanker(valid.head(0))

    for col in ("country", "stock_code", "popularity_score"):
        with pytest.raises(ValueError, match="Missing required columns for popularity ranker"):
            PopularityRanker(valid.drop(col))

    for null_df in (
        pl.DataFrame({"country": [None], "stock_code": ["A"], "popularity_score": [1.0]}),
        pl.DataFrame({"country": ["UK"], "stock_code": [None], "popularity_score": [1.0]}),
        pl.DataFrame({"country": ["UK"], "stock_code": ["A"], "popularity_score": [None]}),
    ):
        with pytest.raises(ValueError, match="contains null values in required columns"):
            PopularityRanker(null_df)

    for bad_score in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="popularity_score must be finite"):
            PopularityRanker(pl.DataFrame({"country": ["UK"], "stock_code": ["A"], "popularity_score": [bad_score]}))

    for bad_score_val in ("1.0", True):
        with pytest.raises(TypeError, match="popularity_score must be a real number"):
            PopularityRanker(
                pl.DataFrame({"country": ["UK"], "stock_code": ["A"], "popularity_score": [bad_score_val]})
            )

    ranker = PopularityRanker(valid)
    with pytest.raises(TypeError, match="country must be a str or None"):
        ranker.score_candidates(123, ["SKU_A"])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="country must be a str or None"):
        ranker.rank_candidates(123, ["SKU_A"])  # type: ignore[arg-type]

    for bad_candidates in ("SKU_A", b"SKU_A", 123, None, {"SKU_A"}):
        with pytest.raises(TypeError, match="candidate_stock_codes must be a sequence of stock codes"):
            ranker.score_candidates("United Kingdom", bad_candidates)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="candidate_stock_codes must be a sequence of stock codes"):
            ranker.rank_candidates("United Kingdom", bad_candidates)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# CrossLayer
# ---------------------------------------------------------------------------


def test_cross_layer_computes_exact_residual_crossing_formula():
    layer = CrossLayer(input_dim=3)
    with torch.no_grad():
        layer.linear.weight.copy_(torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, -1.0]]))
        layer.linear.bias.copy_(torch.tensor([0.5, -0.5, 1.0]))

    x0 = torch.tensor([[2.0, 3.0, 4.0], [-1.0, 0.5, 2.0]], requires_grad=True)
    xl = torch.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, -2.0]], requires_grad=True)

    actual = layer(x0, xl)
    expected = x0 * (xl @ layer.linear.weight.T + layer.linear.bias) + xl

    assert actual.shape == (2, 3)
    assert torch.allclose(actual, expected, atol=1e-6)

    actual.sum().backward()
    assert x0.grad is not None and torch.isfinite(x0.grad).all()
    assert xl.grad is not None and torch.isfinite(xl.grad).all()
    assert layer.linear.weight.grad is not None and torch.isfinite(layer.linear.weight.grad).all()
    assert layer.linear.bias.grad is not None and torch.isfinite(layer.linear.bias.grad).all()

    # Minimum boundary: input_dim=1.
    unit_layer = CrossLayer(input_dim=1)
    assert unit_layer(torch.tensor([[2.0]]), torch.tensor([[3.0]])).shape == (1, 1)


# ---------------------------------------------------------------------------
# DCNRanker
# ---------------------------------------------------------------------------


def test_dcn_ranker_architecture_cross_deep_wiring_and_padding_invariance_after_step():
    torch.manual_seed(17)
    cfg = _make_small_config(
        num_items=10,
        num_countries=4,
        item_emb_dim=6,
        country_emb_dim=3,
        month_emb_dim=2,
        num_cross_layers=3,
        mlp_hidden_dims=[12, 5],  # type: ignore[arg-type]
    )
    model = DCNRanker(cfg)

    expected_input_dim = 2 * cfg.item_emb_dim + cfg.country_emb_dim + cfg.month_emb_dim
    assert model.config.mlp_hidden_dims == (12, 5)
    assert model.item_embedding.num_embeddings == 11
    assert model.country_embedding.num_embeddings == 5
    assert model.month_embedding.num_embeddings == NUM_MONTHS + 1
    assert len(model.cross_layers) == 3
    # Verify parallel Cross + Deep concatenation dimension into the final output head.
    assert model.output_head.in_features == expected_input_dim + cfg.mlp_hidden_dims[-1]

    # Run backward() + AdamW.step() with weight decay over a batch mixing PAD_UNK_IDX=0 and active IDs.
    cand = torch.tensor([1, 2, 0], dtype=torch.long)
    hist = torch.tensor([[3, 0], [0, 0], [4, 5]], dtype=torch.long)
    country = torch.tensor([1, 0, 2], dtype=torch.long)
    month = torch.tensor([6, 0, 12], dtype=torch.long)
    labels = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
    optimizer.zero_grad()
    logits = model(cand, hist, country, month)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()

    # Gradients flow through both Cross and Deep branches while pad row 0 stays exact zero.
    assert all(
        layer.linear.weight.grad is not None and layer.linear.weight.grad.abs().sum().item() > 0.0
        for layer in model.cross_layers
    )
    deep_linear_grads = [module.weight.grad for module in model.deep_network if isinstance(module, torch.nn.Linear)]
    assert deep_linear_grads and all(g is not None and g.abs().sum().item() > 0.0 for g in deep_linear_grads)
    assert torch.equal(model.item_embedding.weight.grad[PAD_UNK_IDX], torch.zeros(6))
    assert torch.equal(model.country_embedding.weight.grad[PAD_UNK_IDX], torch.zeros(3))
    assert torch.equal(model.month_embedding.weight.grad[PAD_UNK_IDX], torch.zeros(2))

    item_row1_before = model.item_embedding.weight[1].detach().clone()
    country_row1_before = model.country_embedding.weight[1].detach().clone()
    month_row6_before = model.month_embedding.weight[6].detach().clone()

    optimizer.step()

    # Padding row 0 must remain exact zeros across all three embedding tables after AdamW.step().
    assert torch.equal(model.item_embedding.weight[PAD_UNK_IDX], torch.zeros(6))
    assert torch.equal(model.country_embedding.weight[PAD_UNK_IDX], torch.zeros(3))
    assert torch.equal(model.month_embedding.weight[PAD_UNK_IDX], torch.zeros(2))
    # Active embedding rows must actually update.
    assert not torch.equal(model.item_embedding.weight[1], item_row1_before)
    assert not torch.equal(model.country_embedding.weight[1], country_row1_before)
    assert not torch.equal(model.month_embedding.weight[6], month_row6_before)

    # Constructor validates config immediately.
    with pytest.raises(TypeError, match="Expected a DCNConfig"):
        DCNRanker("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_items must be >= 1"):
        DCNRanker(_make_small_config(num_items=0))


def test_dcn_ranker_pool_history_mean_matches_exact_masked_average_and_cold_start_zeros():
    cfg = _make_small_config(num_items=4, item_emb_dim=2, history_aggregation=HISTORY_AGGREGATION_MEAN)
    model = DCNRanker(cfg)
    with torch.no_grad():
        model.item_embedding.weight.copy_(
            torch.tensor(
                [
                    [0.0, 0.0],  # PAD_UNK_IDX
                    [2.0, 4.0],  # item 1
                    [6.0, 8.0],  # item 2
                    [10.0, 0.0],  # item 3
                    [-2.0, 2.0],  # item 4
                ]
            )
        )

    history = torch.tensor(
        [
            [0, 0, 0],  # cold-start -> exact [0.0, 0.0]
            [1, 0, 0],  # single valid token -> [2.0, 4.0]
            [1, 2, 0],  # mean of item 1 & 2 -> [4.0, 6.0]
            [1, 2, 3],  # mean of item 1, 2 & 3 -> [6.0, 4.0]
        ],
        dtype=torch.long,
    )
    pooled = model._pool_history_mean(history)
    expected = torch.tensor([[0.0, 0.0], [2.0, 4.0], [4.0, 6.0], [6.0, 4.0]])

    assert torch.allclose(pooled, expected, atol=1e-6)
    assert torch.isfinite(pooled).all()

    pooled.sum().backward()
    assert model.item_embedding.weight.grad is not None
    assert torch.isfinite(model.item_embedding.weight.grad).all()
    assert torch.equal(model.item_embedding.weight.grad[PAD_UNK_IDX], torch.zeros(2))


def test_dcn_ranker_pool_history_target_attention_matches_exact_math_and_cold_start_gradients():
    cfg = _make_small_config(num_items=3, item_emb_dim=2, history_aggregation=HISTORY_AGGREGATION_TARGET_ATTENTION)
    model = DCNRanker(cfg)
    with torch.no_grad():
        model.item_embedding.weight.copy_(
            torch.tensor(
                [
                    [0.0, 0.0],  # PAD_UNK_IDX
                    [1.0, 0.0],  # item 1
                    [0.0, 1.0],  # item 2
                    [1.0, 1.0],  # item 3
                ]
            )
        )

    # Row 0: [1, 2, 0] (partial pad), Row 1: [0, 0, 0] (cold-start),
    # Row 2: [1, 0, 0] (single valid token -> weight 1.0), Row 3: [1, 2, 3] (no padding).
    candidate_pools = torch.tensor([[1, 2], [1, 3], [2, 3], [1, 2]], dtype=torch.long)
    history = torch.tensor([[1, 2, 0], [0, 0, 0], [1, 0, 0], [1, 2, 3]], dtype=torch.long)
    query_emb = model.item_embedding(candidate_pools)

    attended = model._pool_history_target_attention(query_emb, history)

    # Manual scaled dot-product for row 0, candidate item 1 ([1, 0]) against [item 1 ([1,0]), item 2 ([0,1])]:
    # logits = [1/sqrt(2), 0.0]; padding slot 2 masked out.
    scale = math.sqrt(2.0)
    w_match = math.exp(1.0 / scale) / (math.exp(1.0 / scale) + 1.0)
    w_other = 1.0 - w_match
    expected_row0_cand1 = torch.tensor([w_match, w_other])
    expected_row0_cand2 = torch.tensor([w_other, w_match])

    assert attended.shape == (4, 2, 2)
    assert torch.allclose(attended[0, 0], expected_row0_cand1, atol=1e-6)
    assert torch.allclose(attended[0, 1], expected_row0_cand2, atol=1e-6)
    # Candidate 1 and candidate 2 attend differently to the same history.
    assert not torch.allclose(attended[0, 0], attended[0, 1])
    # Cold-start row produces exact zero vectors.
    assert torch.equal(attended[1], torch.zeros(2, 2))
    # Single valid history item receives attention weight 1.0 regardless of query.
    assert torch.allclose(attended[2, 0], torch.tensor([1.0, 0.0]), atol=1e-6)
    assert torch.allclose(attended[2, 1], torch.tensor([1.0, 0.0]), atol=1e-6)
    # Unpadded history [1, 2, 3] queried by item 1 ([1, 0]): dots = [1, 0, 1] / sqrt(2).
    w_full = torch.softmax(torch.tensor([1.0 / scale, 0.0, 1.0 / scale]), dim=0)
    expected_row3_cand1 = (
        w_full[0] * torch.tensor([1.0, 0.0])
        + w_full[1] * torch.tensor([0.0, 1.0])
        + w_full[2] * torch.tensor([1.0, 1.0])
    )
    assert torch.allclose(attended[3, 0], expected_row3_cand1, atol=1e-6)

    # Backward pass through cold-start rows must produce strictly finite gradients (no NaNs from softmax(-inf)).
    loss = attended.sum()
    loss.backward()
    assert model.item_embedding.weight.grad is not None
    assert torch.isfinite(model.item_embedding.weight.grad).all()
    assert torch.equal(model.item_embedding.weight.grad[PAD_UNK_IDX], torch.zeros(2))

    # All-cold-start batch also stays strictly zero and produces finite gradients.
    model.zero_grad()
    all_cold_hist = torch.zeros((2, 3), dtype=torch.long)
    all_cold_out = model._pool_history_target_attention(model.item_embedding(candidate_pools[:2]), all_cold_hist)
    assert torch.equal(all_cold_out, torch.zeros(2, 2, 2))
    all_cold_out.sum().backward()
    assert model.item_embedding.weight.grad is not None
    assert torch.isfinite(model.item_embedding.weight.grad).all()


@pytest.mark.parametrize("history_aggregation", [HISTORY_AGGREGATION_TARGET_ATTENTION, HISTORY_AGGREGATION_MEAN])
def test_dcn_ranker_score_candidate_pool_matches_forward_exactly(history_aggregation: str):
    torch.manual_seed(7)
    cfg = _make_small_config(
        num_items=10,
        num_countries=4,
        dropout=0.3,
        history_aggregation=history_aggregation,
    )
    model = DCNRanker(cfg)
    model.eval()

    candidate_pools = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7], [8, 9, 10, 1]], dtype=torch.long)
    history = torch.tensor([[1, 2, 0], [0, 0, 0], [3, 4, 5]], dtype=torch.long)
    country = torch.tensor([1, 0, 4], dtype=torch.long)
    month = torch.tensor([1, 0, 12], dtype=torch.long)

    pool_logits = model.score_candidate_pool(candidate_pools, history, country, month)
    assert pool_logits.shape == (3, 4)
    assert torch.isfinite(pool_logits).all()

    # Compare against calling forward() column-by-column.
    for col in range(candidate_pools.shape[1]):
        single_logits = model(candidate_pools[:, col], history, country, month)
        assert torch.allclose(pool_logits[:, col], single_logits, atol=1e-6)

    # Boundary: batch_size=1, pool_size=1.
    unit_pool = model.score_candidate_pool(candidate_pools[:1, :1], history[:1], country[:1], month[:1])
    unit_fwd = model(candidate_pools[:1, 0], history[:1], country[:1], month[:1])
    assert unit_pool.shape == (1, 1)
    assert torch.allclose(unit_pool[:, 0], unit_fwd, atol=1e-6)


def test_dcn_ranker_predict_proba_is_deterministic_no_grad_and_restores_training_mode():
    torch.manual_seed(11)
    model = DCNRanker(_make_small_config(dropout=0.5))
    cand = torch.tensor([1, 2, 0], dtype=torch.long)
    hist = torch.tensor([[1, 2], [0, 0], [3, 0]], dtype=torch.long)
    country = torch.tensor([1, 2, 0], dtype=torch.long)
    month = torch.tensor([3, 6, 12], dtype=torch.long)

    # Start in train() mode -> predict_proba switches to eval() internally and restores train().
    model.train()
    probs_1 = model.predict_proba(cand, hist, country, month)
    assert model.training is True
    probs_2 = model.predict_proba(cand, hist, country, month)

    assert torch.equal(probs_1, probs_2)
    assert probs_1.shape == (3,)
    assert probs_1.requires_grad is False
    assert ((probs_1 > 0.0) & (probs_1 < 1.0)).all()

    # Start in eval() mode -> stays in eval() and matches sigmoid(forward).
    model.eval()
    probs_eval = model.predict_proba(cand, hist, country, month)
    assert model.training is False
    with torch.no_grad():
        expected = torch.sigmoid(model(cand, hist, country, month))
    assert torch.allclose(probs_1, expected, atol=1e-6)
    assert torch.equal(probs_eval, probs_1)

    # Training mode is restored even if forward raises.
    model.train()
    with mock.patch.object(model, "forward", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            model.predict_proba(cand, hist, country, month)
    assert model.training is True


# ---------------------------------------------------------------------------
# save_model_artifact & load_model_artifact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("history_aggregation", [HISTORY_AGGREGATION_TARGET_ATTENTION, HISTORY_AGGREGATION_MEAN])
def test_save_and_load_model_artifact_round_trip(tmp_path: Path, history_aggregation: str):
    torch.manual_seed(42)
    cfg = _make_small_config(
        num_items=6,
        num_countries=3,
        dropout=0.25,
        history_aggregation=history_aggregation,
    )
    model = DCNRanker(cfg)
    model.train()  # Verify loaded model is switched to eval() regardless of saved mode.

    target = tmp_path / "nested" / "dir" / "dcn_model.pt"
    saved_path = save_model_artifact(model, target)
    assert saved_path == target.resolve()
    assert saved_path.is_file()

    # Save via str path as well.
    str_target = tmp_path / "str_dir" / "dcn_model.pt"
    saved_from_str = save_model_artifact(model, str(str_target))
    assert saved_from_str == str_target.resolve()
    assert saved_from_str.is_file()

    # Load via both Path and str.
    loaded_from_path = load_model_artifact(saved_path)
    loaded_from_str = load_model_artifact(str(saved_from_str))

    for loaded in (loaded_from_path, loaded_from_str):
        assert loaded.training is False
        assert loaded.config == model.config
        for key, tensor in model.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], tensor)

    cand = torch.tensor([1, 2, 0], dtype=torch.long)
    hist = torch.tensor([[1, 2], [0, 0], [3, 4]], dtype=torch.long)
    country = torch.tensor([1, 2, 0], dtype=torch.long)
    month = torch.tensor([1, 6, 12], dtype=torch.long)
    assert torch.equal(
        model.predict_proba(cand, hist, country, month), loaded_from_path.predict_proba(cand, hist, country, month)
    )


def test_load_model_artifact_rejects_invalid_paths_and_malformed_checkpoints(tmp_path: Path):
    for bad_path in (None, 123, ["m.pt"]):
        with pytest.raises(TypeError, match="artifact_path must be a str or Path"):
            load_model_artifact(bad_path)  # type: ignore[arg-type]

    for blank_path in ("", "   "):
        with pytest.raises(ValueError, match="artifact_path cannot be empty or whitespace"):
            load_model_artifact(blank_path)

    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_model_artifact(tmp_path / "missing.pt")

    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_model_artifact(tmp_path)

    valid_model = DCNRanker(_make_small_config())
    valid_cfg_dict = asdict(valid_model.config)
    valid_state = valid_model.state_dict()

    malformed_cases = [
        ("not_a_dict.pt", [1, 2, 3], 'expected "config" and "state_dict"'),
        ("missing_state.pt", {"config": valid_cfg_dict}, 'expected "config" and "state_dict"'),
        ("missing_config.pt", {"state_dict": valid_state}, 'expected "config" and "state_dict"'),
        ("config_not_dict.pt", {"config": "bad", "state_dict": valid_state}, "expected a dict"),
        (
            "missing_field.pt",
            {"config": {k: v for k, v in valid_cfg_dict.items() if k != "dropout"}, "state_dict": valid_state},
            "Invalid checkpoint config fields",
        ),
        (
            "extra_field.pt",
            {"config": {**valid_cfg_dict, "extra": 1}, "state_dict": valid_state},
            "Invalid checkpoint config fields",
        ),
        (
            "bad_hidden_str.pt",
            {"config": {**valid_cfg_dict, "mlp_hidden_dims": "64"}, "state_dict": valid_state},
            'Invalid checkpoint "mlp_hidden_dims"',
        ),
        (
            "bad_hidden_bytes.pt",
            {"config": {**valid_cfg_dict, "mlp_hidden_dims": b"64"}, "state_dict": valid_state},
            'Invalid checkpoint "mlp_hidden_dims"',
        ),
        (
            "bad_hidden_int.pt",
            {"config": {**valid_cfg_dict, "mlp_hidden_dims": 64}, "state_dict": valid_state},
            'Invalid checkpoint "mlp_hidden_dims"',
        ),
        (
            "state_not_dict.pt",
            {"config": valid_cfg_dict, "state_dict": [1, 2]},
            'Invalid checkpoint "state_dict"',
        ),
        (
            "invalid_dropout_value.pt",
            {"config": {**valid_cfg_dict, "dropout": 1.5}, "state_dict": valid_state},
            "dropout must be in",
        ),
        (
            "invalid_agg_value.pt",
            {"config": {**valid_cfg_dict, "history_aggregation": "max"}, "state_dict": valid_state},
            "history_aggregation must be one of",
        ),
    ]

    for filename, payload, error_pattern in malformed_cases:
        ckpt_path = tmp_path / filename
        torch.save(payload, ckpt_path)
        with pytest.raises(ValueError, match=error_pattern):
            load_model_artifact(ckpt_path)

    # Mismatched state_dict keys and tensor shapes fail during model.load_state_dict.
    bad_weights_path = tmp_path / "bad_weights.pt"
    torch.save({"config": valid_cfg_dict, "state_dict": {"wrong_key": torch.zeros(1)}}, bad_weights_path)
    with pytest.raises(RuntimeError):
        load_model_artifact(bad_weights_path)

    bad_shape_state = dict(valid_state)
    bad_shape_state["output_head.bias"] = torch.zeros(5)
    bad_shape_path = tmp_path / "bad_shape.pt"
    torch.save({"config": valid_cfg_dict, "state_dict": bad_shape_state}, bad_shape_path)
    with pytest.raises(RuntimeError):
        load_model_artifact(bad_shape_path)

    # Truncated binary checkpoint is rejected cleanly.
    valid_path = save_model_artifact(valid_model, tmp_path / "valid.pt")
    truncated_path = tmp_path / "truncated.pt"
    truncated_path.write_bytes(valid_path.read_bytes()[:64])
    with pytest.raises(RuntimeError):
        load_model_artifact(truncated_path)


class _UnsafePicklePayload:
    """Helper mimicking a malicious pickle payload to verify weights_only=True enforcement."""

    def __reduce__(self):
        return (eval, ("1 + 1",))


def test_load_model_artifact_blocks_unsafe_pickle_execution(tmp_path: Path):
    unsafe_path = tmp_path / "unsafe.pt"
    with unsafe_path.open("wb") as handle:
        pickle.dump(_UnsafePicklePayload(), handle, protocol=2)

    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        load_model_artifact(unsafe_path)


@pytest.mark.parametrize(
    "history_aggregation",
    [HISTORY_AGGREGATION_MEAN, HISTORY_AGGREGATION_TARGET_ATTENTION],
)
def test_dcn_ranker_interleaved_padding_history_matches_right_padded(history_aggregation: str):
    torch.manual_seed(11)
    model = DCNRanker(_make_small_config(dropout=0.0, history_aggregation=history_aggregation))
    model.eval()

    cand = torch.tensor([3, 3], dtype=torch.long)
    hist = torch.tensor([[1, 0, 2], [1, 2, 0]], dtype=torch.long)
    country = torch.tensor([1, 1], dtype=torch.long)
    month = torch.tensor([6, 6], dtype=torch.long)

    logits = model(cand, hist, country, month)
    assert torch.isfinite(logits).all()
    assert logits[0].item() == pytest.approx(logits[1].item(), abs=1e-6)

    pool_logits = model.score_candidate_pool(
        torch.tensor([[3, 4], [3, 4]], dtype=torch.long),
        hist,
        country,
        month,
    )
    assert torch.isfinite(pool_logits).all()
    assert torch.allclose(pool_logits[0], pool_logits[1], atol=1e-6)
    assert pool_logits[0, 0].item() == pytest.approx(logits[0].item(), abs=1e-6)

    # Backward pass over interleaved padding produces finite gradients.
    model.train()
    loss = model(cand, hist, country, month).sum()
    loss.backward()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()
