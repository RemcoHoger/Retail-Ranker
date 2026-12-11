"""Unit tests for ``src/retail_ranker/evaluation.py``.

Covers tie-aware HitRate@K math (including tie-straddling and non-finite guards),
deterministic without-replacement candidate pool sampling, batched DCN and
Popularity candidate pool scoring, multi-batch test BCE loss with training-mode
restoration, and full ``evaluate_ranking_models`` benchmarking, chunking
invariance, catalog filtering, and input validation.

Dependencies:
    - ``pytest``, ``numpy``, ``polars``, ``torch``, ``sklearn``, and
      ``unittest.mock``.
"""

from unittest import mock

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import ndcg_score
import torch
from torch import nn

from retail_ranker import evaluation
from retail_ranker.evaluation import (
    _compute_test_bce_loss,
    _compute_tie_aware_hit_rate_sum,
    _sample_candidate_pools,
    _score_candidate_pools_dcn,
    _score_candidate_pools_popularity,
    evaluate_promotion_gate,
    evaluate_ranking_models,
)
from retail_ranker.features import GLOBAL_COUNTRY_KEY
from retail_ranker.models import DCNConfig, DCNRanker, PopularityRanker


def _make_eval_fixture(
    num_items: int = 6, num_countries: int = 2
) -> tuple[pl.DataFrame, DCNRanker, PopularityRanker, dict[str, dict[str, int]]]:
    """Create a deterministic self-consistent test DataFrame, DCN, PopularityRanker, and mappings."""
    torch.manual_seed(0)
    item_to_idx = {f"SKU_{i}": i for i in range(1, num_items + 1)}
    country_to_idx = (
        {"United Kingdom": 1, "France": 2} if num_countries == 2 else {f"C_{i}": i for i in range(1, num_countries + 1)}
    )
    mappings = {"item_to_idx": item_to_idx, "country_to_idx": country_to_idx}

    pop_rows = []
    for idx, code in enumerate(item_to_idx, start=1):
        score = idx / num_items
        pop_rows.append(("United Kingdom", code, score))
        pop_rows.append(("France", code, 1.0 - score + (1.0 / num_items)))
        pop_rows.append((GLOBAL_COUNTRY_KEY, code, score))
    pop_df = pl.DataFrame(
        {
            "country": [r[0] for r in pop_rows],
            "stock_code": [r[1] for r in pop_rows],
            "popularity_score": [r[2] for r in pop_rows],
        }
    )
    pop_ranker = PopularityRanker(pop_df)

    config = DCNConfig(
        num_items=num_items,
        num_countries=num_countries,
        item_emb_dim=4,
        country_emb_dim=2,
        month_emb_dim=2,
        num_cross_layers=1,
        mlp_hidden_dims=(6,),
        dropout=0.1,
    )
    dcn_model = DCNRanker(config)

    # Mix of in-catalog positives, out-of-catalog positive (idx=0), and negative interactions.
    test_df = pl.DataFrame(
        {
            "candidate_item_idx": pl.Series([1, 2, 3, 4, 5, 0, 2, 3], dtype=pl.Int64),
            "history_item_indices": pl.Series(
                [[1, 2], [0], [3, 4], [1], [2, 5], [1], [1, 2], [0]], dtype=pl.List(pl.Int64)
            ),
            "country_idx": pl.Series([1, 2, 1, 0, 2, 1, 1, 2], dtype=pl.Int64),
            "month": pl.Series([1, 6, 12, 3, 9, 4, 1, 6], dtype=pl.Int64),
            "label": pl.Series([1, 1, 1, 1, 1, 1, 0, 0], dtype=pl.Int8),
        }
    )
    return test_df, dcn_model, pop_ranker, mappings


# ---------------------------------------------------------------------------
# _compute_tie_aware_hit_rate_sum
# ---------------------------------------------------------------------------


def test_compute_tie_aware_hit_rate_sum_distinct_and_tied_scores():
    # Strictly distinct scores: positive in col 0.
    scores = np.array(
        [
            [0.9, 0.5, 0.4, 0.1],  # rank 1 -> hit for k=2 (1.0)
            [0.5, 0.9, 0.4, 0.1],  # rank 2 -> hit for k=2 (1.0)
            [0.3, 0.9, 0.5, 0.1],  # rank 3 -> miss for k=2 (0.0)
        ]
    )
    assert _compute_tie_aware_hit_rate_sum(scores, k=2) == pytest.approx(2.0)
    assert _compute_tie_aware_hit_rate_sum(scores, k=1) == pytest.approx(1.0)
    assert _compute_tie_aware_hit_rate_sum(scores, k=10) == pytest.approx(3.0)

    # All equal scores across 5 candidates with k=2 -> exact expected hit prob 2/5 = 0.4.
    all_tied = np.full((3, 5), 0.5)
    assert _compute_tie_aware_hit_rate_sum(all_tied, k=2) == pytest.approx(3 * (2.0 / 5.0))

    # Partial ties straddling k=2:
    # Row 0: 1 strictly greater (0.9), 2 negatives tied with positive (0.5) -> (2 - 1) / (2 + 1) = 1/3.
    # Row 1: 0 strictly greater, 1 negative tied -> (2 - 0) / (1 + 1) = 1.0 (clipped).
    # Row 2: 2 strictly greater, 1 negative tied -> (2 - 2) / (1 + 1) = 0.0 (clipped).
    partial_ties = np.array(
        [
            [0.5, 0.9, 0.5, 0.5, 0.1],
            [0.5, 0.5, 0.2, 0.1, 0.0],
            [0.5, 0.9, 0.8, 0.5, 0.1],
        ]
    )
    assert _compute_tie_aware_hit_rate_sum(partial_ties, k=2) == pytest.approx((1.0 / 3.0) + 1.0 + 0.0)

    # At k=1, tie-aware HitRate@1 must match sklearn.metrics.ndcg_score(y_true, scores, k=1) identically.
    y_true = np.zeros_like(partial_ties, dtype=np.int8)
    y_true[:, 0] = 1
    expected_ndcg_at_1 = float(ndcg_score(y_true, partial_ties, k=1)) * len(partial_ties)
    assert _compute_tie_aware_hit_rate_sum(partial_ties, k=1) == pytest.approx(expected_ndcg_at_1)

    # Boundary cases: k > pool_size clips to 1.0, pool_size=1 always hits, empty batch returns 0.0.
    assert _compute_tie_aware_hit_rate_sum(all_tied, k=10) == pytest.approx(3.0)
    assert _compute_tie_aware_hit_rate_sum(np.array([[0.2], [0.8]]), k=1) == pytest.approx(2.0)
    assert _compute_tie_aware_hit_rate_sum(np.empty((0, 4), dtype=np.float64), k=2) == 0.0


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_compute_tie_aware_hit_rate_sum_rejects_non_finite_scores(bad_val: float):
    scores = np.array([[0.5, bad_val, 0.1]])
    with pytest.raises(ValueError, match="Ranking scores contain non-finite values"):
        _compute_tie_aware_hit_rate_sum(scores, k=1)


# ---------------------------------------------------------------------------
# _sample_candidate_pools
# ---------------------------------------------------------------------------


def test_sample_candidate_pools_excludes_positive_samples_distinct_and_is_deterministic():
    # Non-contiguous catalog indices verify slot-to-item mapping (slot != item_idx - 1).
    catalog = np.array([10, 20, 35, 50, 99], dtype=np.int64)
    idx_to_pos = {int(idx): slot for slot, idx in enumerate(catalog)}
    positives = np.array([10, 35, 99], dtype=np.int64)

    # Boundary: num_eval_negatives == catalog_size - 1 -> every other catalog item sampled.
    pools_a = _sample_candidate_pools(
        positives, catalog, idx_to_pos, num_eval_negatives=4, rng=np.random.default_rng(42)
    )
    pools_b = _sample_candidate_pools(
        positives, catalog, idx_to_pos, num_eval_negatives=4, rng=np.random.default_rng(42)
    )

    assert np.array_equal(pools_a, pools_b)
    assert pools_a.shape == (3, 5)
    assert pools_a.dtype == np.int64
    assert np.array_equal(pools_a[:, 0], positives)
    for row_idx, pos in enumerate(positives):
        negatives = pools_a[row_idx, 1:]
        assert pos not in negatives
        assert len(set(negatives.tolist())) == 4
        assert set(negatives.tolist()) == set(catalog.tolist()) - {int(pos)}

    # Different seeds produce distinct negative pools when num_eval_negatives < catalog_size - 1.
    large_catalog = np.arange(1, 51, dtype=np.int64)
    large_idx_to_pos = {int(idx): slot for slot, idx in enumerate(large_catalog)}
    sample_1 = _sample_candidate_pools(
        np.array([1, 25, 50], dtype=np.int64),
        large_catalog,
        large_idx_to_pos,
        num_eval_negatives=5,
        rng=np.random.default_rng(1),
    )
    sample_2 = _sample_candidate_pools(
        np.array([1, 25, 50], dtype=np.int64),
        large_catalog,
        large_idx_to_pos,
        num_eval_negatives=5,
        rng=np.random.default_rng(2),
    )
    assert not np.array_equal(sample_1[:, 1:], sample_2[:, 1:])

    # Out-of-catalog positive (pos_catalog_slot is None branch): negatives drawn from full catalog.
    oob_pools = _sample_candidate_pools(
        np.array([777], dtype=np.int64), catalog, idx_to_pos, num_eval_negatives=3, rng=np.random.default_rng(7)
    )
    assert oob_pools.shape == (1, 4)
    assert oob_pools[0, 0] == 777
    assert len(set(oob_pools[0, 1:].tolist())) == 3
    assert set(oob_pools[0, 1:].tolist()).issubset(set(catalog.tolist()))

    # Empty chunk produces an empty 2D int64 array with expected width.
    empty_pools = _sample_candidate_pools(
        np.empty((0,), dtype=np.int64), catalog, idx_to_pos, num_eval_negatives=2, rng=np.random.default_rng(0)
    )
    assert empty_pools.shape == (0, 3)
    assert empty_pools.dtype == np.int64


# ---------------------------------------------------------------------------
# _score_candidate_pools_dcn, _score_candidate_pools_popularity, _compute_test_bce_loss
# ---------------------------------------------------------------------------


def test_score_candidate_pools_dcn_and_popularity_helpers():
    _, dcn_model, pop_ranker, mappings = _make_eval_fixture(num_items=4, num_countries=2)
    idx_to_item = {v: k for k, v in mappings["item_to_idx"].items()}
    idx_to_country = {v: k for k, v in mappings["country_to_idx"].items()}

    # DCN scoring on valid indices.
    dcn_pools = np.array([[1, 2, 3], [4, 1, 2]], dtype=np.int64)
    history = torch.tensor([[1, 2], [0, 0]], dtype=torch.long)
    country = torch.tensor([1, 0], dtype=torch.long)
    month = torch.tensor([1, 12], dtype=torch.long)

    dcn_model.eval()
    dcn_scores = _score_candidate_pools_dcn(dcn_model, dcn_pools, history, country, month)
    assert dcn_scores.shape == (2, 3)
    assert dcn_scores.dtype == np.float32
    assert np.all((dcn_scores > 0.0) & (dcn_scores < 1.0))

    with torch.no_grad():
        expected_dcn = torch.sigmoid(
            dcn_model.score_candidate_pool(torch.from_numpy(dcn_pools), history, country, month)
        ).numpy()
    assert np.allclose(dcn_scores, expected_dcn, atol=1e-6)

    # Non-contiguous (reversed-stride) candidate pools are handled safely via np.ascontiguousarray.
    reversed_scores = _score_candidate_pools_dcn(dcn_model, dcn_pools[:, ::-1], history, country, month)
    assert np.allclose(reversed_scores, expected_dcn[:, ::-1], atol=1e-6)

    # Popularity scoring routes country_idx=2 (France, distinct from GLOBAL), country_idx=0 (GLOBAL), and unseen item 99 (0.0).
    france_and_global_pools = np.array([[1, 2, 3], [4, 1, 99], [1, 4, 2]], dtype=np.int64)
    pop_scores = _score_candidate_pools_popularity(
        pop_ranker, france_and_global_pools, np.array([2, 0, 1], dtype=np.int64), idx_to_item, idx_to_country
    )
    assert pop_scores.shape == (3, 3)
    # France scores are inverted: SKU_1=1.0, SKU_2=0.75, SKU_3=0.5 (distinct from GLOBAL [0.25, 0.5, 0.75]).
    assert pop_scores[0].tolist() == pytest.approx([1.0, 0.75, 0.5])
    # Unmapped country_idx=0 falls back to GLOBAL; unseen item 99 -> 0.0.
    assert pop_scores[1].tolist() == pytest.approx([1.0, 0.25, 0.0])
    # UK (country_idx=1): SKU_1=0.25, SKU_4=1.0, SKU_2=0.5.
    assert pop_scores[2].tolist() == pytest.approx([0.25, 1.0, 0.5])


def test_compute_test_bce_loss_matches_manual_bce_across_batches_and_restores_mode(monkeypatch):
    test_df, dcn_model, _, _ = _make_eval_fixture()
    dcn_model.train()  # Verify eval() is used during loss computation and train() is restored afterwards.

    # Force multi-batch accumulation with tiny batch size.
    monkeypatch.setattr(evaluation, "EVAL_BCE_BATCH_SIZE", 3)
    loss_batched = _compute_test_bce_loss(dcn_model, test_df, max_history_len=4)
    assert dcn_model.training is True

    # Exact manual full-batch BCEWithLogitsLoss in eval mode.
    dcn_model.eval()
    with torch.no_grad():
        cand = torch.tensor(test_df["candidate_item_idx"].to_list(), dtype=torch.long)
        hist = torch.tensor(
            [
                [1, 2, 0, 0],
                [0, 0, 0, 0],
                [3, 4, 0, 0],
                [1, 0, 0, 0],
                [2, 5, 0, 0],
                [1, 0, 0, 0],
                [1, 2, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        country = torch.tensor(test_df["country_idx"].to_list(), dtype=torch.long)
        month = torch.tensor(test_df["month"].to_list(), dtype=torch.long)
        labels = torch.tensor(test_df["label"].to_list(), dtype=torch.float32)
        expected_loss = nn.BCEWithLogitsLoss()(dcn_model(cand, hist, country, month), labels).item()

    assert loss_batched == pytest.approx(expected_loss, rel=1e-6)

    # Starting in eval() mode keeps model in eval() mode.
    dcn_model.eval()
    assert _compute_test_bce_loss(dcn_model, test_df, max_history_len=4) == pytest.approx(expected_loss, rel=1e-6)
    assert dcn_model.training is False

    # Mode is restored even if model raises mid-batch.
    dcn_model.train()
    with mock.patch.object(dcn_model, "forward", side_effect=RuntimeError("eval failed")):
        with pytest.raises(RuntimeError, match="eval failed"):
            _compute_test_bce_loss(dcn_model, test_df, max_history_len=4)
    assert dcn_model.training is True


# ---------------------------------------------------------------------------
# evaluate_ranking_models
# ---------------------------------------------------------------------------


def test_evaluate_ranking_models_exact_metrics_determinism_and_chunking_invariance(monkeypatch):
    # Controlled 2-item catalog with num_eval_negatives=1 -> every pool has exact 2 items [pos, other].
    mappings = {"item_to_idx": {"SKU_1": 1, "SKU_2": 2}, "country_to_idx": {"UK": 1}}
    pop_df = pl.DataFrame(
        {
            "country": ["UK", "UK", GLOBAL_COUNTRY_KEY, GLOBAL_COUNTRY_KEY],
            "stock_code": ["SKU_1", "SKU_2", "SKU_1", "SKU_2"],
            "popularity_score": [1.0, 0.2, 1.0, 0.2],
        }
    )
    pop_ranker = PopularityRanker(pop_df)
    dcn_model = DCNRanker(
        DCNConfig(
            num_items=2,
            num_countries=1,
            item_emb_dim=4,
            country_emb_dim=2,
            month_emb_dim=2,
            mlp_hidden_dims=(4,),
            dropout=0.0,
        )
    )
    # 3 evaluable positives: SKU_1 (pop wins rank 1 -> hit=1, ndcg=1), SKU_2 (pop loses rank 2 -> hit=0, ndcg=0), SKU_1 (hit=1, ndcg=1).
    # Plus 1 out-of-catalog positive (idx=0, ignored in ranking metrics) and 1 negative row.
    test_df = pl.DataFrame(
        {
            "candidate_item_idx": pl.Series([1, 2, 1, 0, 2], dtype=pl.Int64),
            "history_item_indices": pl.Series([[1], [2], [0], [1], [1]], dtype=pl.List(pl.Int64)),
            "country_idx": pl.Series([1, 1, 1, 1, 1], dtype=pl.Int64),
            "month": pl.Series([1, 2, 3, 4, 5], dtype=pl.Int64),
            "label": pl.Series([1, 1, 1, 1, 0], dtype=pl.Int8),
        }
    )

    dcn_model.train()
    metrics_full = evaluate_ranking_models(
        test_df, dcn_model, pop_ranker, mappings, k=1, num_eval_negatives=1, max_history_len=3, seed=42
    )
    assert dcn_model.training is True

    # Exact popularity metrics for k=1: 2 hits out of 3 positives.
    expected_pop_ndcg = float(ndcg_score([[1, 0], [1, 0], [1, 0]], [[1.0, 0.2], [0.2, 1.0], [1.0, 0.2]], k=1))
    assert set(metrics_full.keys()) == {"popularity", "dcn"}
    assert metrics_full["popularity"]["hit_rate_at_k"] == pytest.approx(2.0 / 3.0)
    assert metrics_full["popularity"]["ndcg_at_k"] == pytest.approx(expected_pop_ndcg)

    # Exact DCN metrics for the 3 deterministic 2-item pools ([1, 2], [2, 1], [1, 2]) and full 5-row BCE loss.
    dcn_model.eval()
    exact_pools = np.array([[1, 2], [2, 1], [1, 2]], dtype=np.int64)
    pos_hist = torch.tensor([[1, 0, 0], [2, 0, 0], [0, 0, 0]], dtype=torch.long)
    pos_country = torch.tensor([1, 1, 1], dtype=torch.long)
    pos_month = torch.tensor([1, 2, 3], dtype=torch.long)
    exact_dcn_scores = _score_candidate_pools_dcn(dcn_model, exact_pools, pos_hist, pos_country, pos_month)
    y_true = np.array([[1, 0], [1, 0], [1, 0]], dtype=np.int8)
    expected_dcn_hr = _compute_tie_aware_hit_rate_sum(exact_dcn_scores, k=1) / 3.0
    expected_dcn_ndcg = float(ndcg_score(y_true, exact_dcn_scores, k=1))
    expected_dcn_bce = _compute_test_bce_loss(dcn_model, test_df, max_history_len=3)

    assert metrics_full["dcn"]["hit_rate_at_k"] == pytest.approx(expected_dcn_hr, abs=1e-6)
    assert metrics_full["dcn"]["ndcg_at_k"] == pytest.approx(expected_dcn_ndcg, abs=1e-6)
    assert metrics_full["dcn"]["bce_loss"] == pytest.approx(expected_dcn_bce, abs=1e-6)

    # Multi-chunk execution (EVAL_CHUNK_SIZE=2 over 3 positives -> chunks of 2 and 1) must match single-chunk exactly.
    monkeypatch.setattr(evaluation, "EVAL_CHUNK_SIZE", 2)
    metrics_chunked = evaluate_ranking_models(
        test_df, dcn_model, pop_ranker, mappings, k=1, num_eval_negatives=1, max_history_len=3, seed=42
    )
    assert metrics_chunked["popularity"]["hit_rate_at_k"] == pytest.approx(metrics_full["popularity"]["hit_rate_at_k"])
    assert metrics_chunked["popularity"]["ndcg_at_k"] == pytest.approx(metrics_full["popularity"]["ndcg_at_k"])
    assert metrics_chunked["dcn"]["hit_rate_at_k"] == pytest.approx(metrics_full["dcn"]["hit_rate_at_k"])
    assert metrics_chunked["dcn"]["ndcg_at_k"] == pytest.approx(metrics_full["dcn"]["ndcg_at_k"])
    assert metrics_chunked["dcn"]["bce_loss"] == pytest.approx(metrics_full["dcn"]["bce_loss"])
    assert dcn_model.training is False

    # Training mode is restored even if scoring fails mid-evaluation.
    dcn_model.train()
    with mock.patch("retail_ranker.evaluation._score_candidate_pools_dcn", side_effect=RuntimeError("scoring crash")):
        with pytest.raises(RuntimeError, match="scoring crash"):
            evaluate_ranking_models(
                test_df, dcn_model, pop_ranker, mappings, k=1, num_eval_negatives=1, max_history_len=3
            )
    assert dcn_model.training is True


class _HistoryMatchingDCNRanker(DCNRanker):
    """Deterministic DCNRanker scorer assigning ``+5 * sign`` when candidate matches history[0]."""

    def __init__(self, config: DCNConfig, *, sign: float) -> None:
        super().__init__(config)
        self._sign = float(sign)

    def forward(
        self,
        candidate_item_idx: torch.Tensor,
        history_item_indices: torch.Tensor,
        country_idx: torch.Tensor,
        month: torch.Tensor,
    ) -> torch.Tensor:
        matches = (candidate_item_idx == history_item_indices[:, 0]).to(torch.float32)
        return self._sign * (10.0 * matches - 5.0)

    def score_candidate_pool(
        self,
        candidate_item_indices: torch.Tensor,
        history_item_indices: torch.Tensor,
        country_idx: torch.Tensor,
        month: torch.Tensor,
    ) -> torch.Tensor:
        matches = (candidate_item_indices == history_item_indices[:, :1]).to(torch.float32)
        return self._sign * (10.0 * matches - 5.0)


def test_evaluate_ranking_models_seed_determinism_mean_pooling_and_discrimination():
    test_df, _, pop_ranker, mappings = _make_eval_fixture(num_items=12, num_countries=2)
    mean_config = DCNConfig(
        num_items=12,
        num_countries=2,
        item_emb_dim=4,
        country_emb_dim=2,
        month_emb_dim=2,
        num_cross_layers=1,
        mlp_hidden_dims=(6,),
        dropout=0.0,
        history_aggregation="mean",
    )
    mean_model = DCNRanker(mean_config)

    run_a = evaluate_ranking_models(
        test_df, mean_model, pop_ranker, mappings, k=2, num_eval_negatives=3, max_history_len=3, seed=101
    )
    run_b = evaluate_ranking_models(
        test_df, mean_model, pop_ranker, mappings, k=2, num_eval_negatives=3, max_history_len=3, seed=101
    )
    assert run_a == run_b

    # Verify a different seed actually draws different candidate pools (and changes ranking metrics for at least one seed).
    different_seed_seen = False
    for alt_seed in (1, 2, 3, 4, 5):
        alt_run = evaluate_ranking_models(
            test_df, mean_model, pop_ranker, mappings, k=2, num_eval_negatives=3, max_history_len=3, seed=alt_seed
        )
        assert alt_run["dcn"]["bce_loss"] == pytest.approx(run_a["dcn"]["bce_loss"])
        if (
            alt_run["popularity"] != run_a["popularity"]
            or alt_run["dcn"]["hit_rate_at_k"] != run_a["dcn"]["hit_rate_at_k"]
        ):
            different_seed_seen = True
            break
    assert different_seed_seen is True

    # Oracle vs. inverted scorer discrimination: positive always matches history[0], negative never does.
    discrim_df = pl.DataFrame(
        {
            "candidate_item_idx": pl.Series([1, 2, 3, 4, 5, 6], dtype=pl.Int64),
            "history_item_indices": pl.Series([[1], [2], [3], [4], [1], [2]], dtype=pl.List(pl.Int64)),
            "country_idx": pl.Series([1, 2, 1, 2, 1, 2], dtype=pl.Int64),
            "month": pl.Series([1, 2, 3, 4, 5, 6], dtype=pl.Int64),
            "label": pl.Series([1, 1, 1, 1, 0, 0], dtype=pl.Int8),
        }
    )
    oracle_metrics = evaluate_ranking_models(
        discrim_df,
        _HistoryMatchingDCNRanker(mean_config, sign=1.0),
        pop_ranker,
        mappings,
        k=2,
        num_eval_negatives=3,
        max_history_len=2,
        seed=42,
    )
    inverted_metrics = evaluate_ranking_models(
        discrim_df,
        _HistoryMatchingDCNRanker(mean_config, sign=-1.0),
        pop_ranker,
        mappings,
        k=2,
        num_eval_negatives=3,
        max_history_len=2,
        seed=42,
    )
    assert oracle_metrics["dcn"]["hit_rate_at_k"] == pytest.approx(1.0)
    assert oracle_metrics["dcn"]["ndcg_at_k"] == pytest.approx(1.0)
    assert inverted_metrics["dcn"]["hit_rate_at_k"] == pytest.approx(0.0)
    assert inverted_metrics["dcn"]["ndcg_at_k"] == pytest.approx(0.0)
    assert oracle_metrics["dcn"]["bce_loss"] < 0.05
    assert inverted_metrics["dcn"]["bce_loss"] > 4.0


def test_evaluate_ranking_models_rejects_invalid_inputs_and_vocab_mismatches():
    test_df, dcn_model, pop_ranker, mappings = _make_eval_fixture(num_items=6, num_countries=2)

    with pytest.raises(ValueError, match="Input DataFrame is empty for ranking model evaluation"):
        evaluate_ranking_models(test_df.head(0), dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=2)

    dup_mappings = {
        "item_to_idx": {"SKU_1": 1, "SKU_2": 1},
        "country_to_idx": mappings["country_to_idx"],
    }
    with pytest.raises(ValueError, match="Duplicate index 1 found in item_to_idx"):
        evaluate_ranking_models(test_df, dcn_model, pop_ranker, dup_mappings, k=2, num_eval_negatives=1)

    with pytest.raises(TypeError, match="Expected a DCNRanker for dcn_model"):
        evaluate_ranking_models(test_df, "not_dcn", pop_ranker, mappings, k=2, num_eval_negatives=2)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Expected a PopularityRanker for popularity_ranker"):
        evaluate_ranking_models(test_df, dcn_model, "not_pop", mappings, k=2, num_eval_negatives=2)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="k must be >= 1"):
        evaluate_ranking_models(test_df, dcn_model, pop_ranker, mappings, k=0, num_eval_negatives=2)

    with pytest.raises(ValueError, match="num_eval_negatives must be >= 1"):
        evaluate_ranking_models(test_df, dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=0)

    with pytest.raises(ValueError, match="max_history_len must be >= 1"):
        evaluate_ranking_models(test_df, dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=2, max_history_len=0)

    with pytest.raises(TypeError, match="seed must be an int"):
        evaluate_ranking_models(test_df, dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=2, seed=True)

    # Mapping index exceeds model vocab bounds.
    bad_item_mappings = {
        "item_to_idx": {**mappings["item_to_idx"], "SKU_OOB": 7},
        "country_to_idx": mappings["country_to_idx"],
    }
    with pytest.raises(ValueError, match="item_to_idx max index \\(7\\) exceeds dcn_model.config.num_items \\(6\\)"):
        evaluate_ranking_models(test_df, dcn_model, pop_ranker, bad_item_mappings, k=2, num_eval_negatives=2)

    bad_country_mappings = {
        "item_to_idx": mappings["item_to_idx"],
        "country_to_idx": {**mappings["country_to_idx"], "Germany": 3},
    }
    with pytest.raises(
        ValueError, match="country_to_idx max index \\(3\\) exceeds dcn_model.config.num_countries \\(2\\)"
    ):
        evaluate_ranking_models(test_df, dcn_model, pop_ranker, bad_country_mappings, k=2, num_eval_negatives=2)

    # Catalog too small for requested num_eval_negatives (size 6 <= 6).
    with pytest.raises(
        ValueError, match="Item catalog size \\(6\\) must be strictly greater than num_eval_negatives \\(6\\)"
    ):
        evaluate_ranking_models(test_df, dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=6)

    # Test DataFrame candidate_item_idx / country_idx / history_item_indices exceed model vocab bounds.
    oob_cand_df = test_df.with_columns(pl.lit(9, dtype=pl.Int64).alias("candidate_item_idx"))
    with pytest.raises(ValueError, match="candidate_item_idx \\(9\\) exceeds dcn_model.config.num_items \\(6\\)"):
        evaluate_ranking_models(oob_cand_df, dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=2)

    oob_country_df = test_df.with_columns(pl.lit(5, dtype=pl.Int64).alias("country_idx"))
    with pytest.raises(ValueError, match="country_idx \\(5\\) exceeds dcn_model.config.num_countries \\(2\\)"):
        evaluate_ranking_models(oob_country_df, dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=2)

    oob_hist_df = test_df.with_columns(
        pl.Series("history_item_indices", [[9]] * test_df.height, dtype=pl.List(pl.Int64))
    )
    with pytest.raises(ValueError, match="history_item_indices value \\(9\\) exceeds config.num_items \\(6\\)"):
        evaluate_ranking_models(oob_hist_df, dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=2)

    # No evaluable positive in-catalog interactions (all negative, or only idx=0 positives).
    all_neg_df = test_df.with_columns(pl.lit(0, dtype=pl.Int8).alias("label"))
    with pytest.raises(ValueError, match="contains no evaluable positive in-catalog interactions"):
        evaluate_ranking_models(all_neg_df, dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=2)

    oob_pos_only = test_df.with_columns(pl.lit(0, dtype=pl.Int64).alias("candidate_item_idx"))
    with pytest.raises(ValueError, match="contains no evaluable positive in-catalog interactions"):
        evaluate_ranking_models(oob_pos_only, dcn_model, pop_ranker, mappings, k=2, num_eval_negatives=2)


def test_evaluate_promotion_gate_handles_promote_tie_demote_and_invalid_inputs():
    promoted = evaluate_promotion_gate(
        {
            "dcn": {"ndcg_at_k": 0.45, "hit_rate_at_k": 0.6},
            "popularity": {"ndcg_at_k": 0.30, "hit_rate_at_k": 0.4},
        }
    )
    assert promoted.champion_model == "dcn"
    assert promoted.dcn_promoted is True
    assert promoted.metric_name == "ndcg_at_k"
    assert promoted.lift == pytest.approx(0.15)
    assert promoted.min_lift == 0.0

    # Strict > threshold: tie or insufficient lift demotes to popularity.
    tie_decision = evaluate_promotion_gate(
        {"dcn": {"ndcg_at_k": 0.30}, "popularity": {"ndcg_at_k": 0.30}},
    )
    assert tie_decision.champion_model == "popularity"
    assert tie_decision.dcn_promoted is False
    assert tie_decision.lift == pytest.approx(0.0)

    insufficient_lift = evaluate_promotion_gate(
        {"dcn": {"ndcg_at_k": 0.32}, "popularity": {"ndcg_at_k": 0.30}},
        min_ndcg_lift=0.05,
    )
    assert insufficient_lift.champion_model == "popularity"
    assert insufficient_lift.dcn_promoted is False
    assert insufficient_lift.min_lift == 0.05

    with pytest.raises(TypeError, match="metrics must be a dict"):
        evaluate_promotion_gate("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing required model key 'popularity'"):
        evaluate_promotion_gate({"dcn": {"ndcg_at_k": 0.4}})
    with pytest.raises(TypeError, match="metrics\\['dcn'\\] must be a dict"):
        evaluate_promotion_gate({"dcn": [], "popularity": {"ndcg_at_k": 0.4}})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="missing 'ndcg_at_k'"):
        evaluate_promotion_gate({"dcn": {}, "popularity": {"ndcg_at_k": 0.4}})
    with pytest.raises(ValueError, match="min_ndcg_lift must be finite"):
        evaluate_promotion_gate(
            {"dcn": {"ndcg_at_k": 0.4}, "popularity": {"ndcg_at_k": 0.3}},
            min_ndcg_lift=float("nan"),
        )
