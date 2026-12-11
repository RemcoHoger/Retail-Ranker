"""Offline ranking evaluation comparing Popularity Baseline and DCNRanker.

This module benchmarks a trained ``DCNRanker`` against a fitted
``PopularityRanker`` on identical deterministic test candidate pools using
tie-aware HitRate@K, ``sklearn.metrics.ndcg_score`` (NDCG@K), and test Binary
Cross-Entropy loss.

Dependencies:
 * numpy (deterministic candidate-pool sampling and metric aggregation)
 * polars (filtering evaluable positive test purchases)
 * scikit-learn (``ndcg_score`` for standard tie-handling and discounting)
 * torch (batched CPU inference for DCNRanker)
 * configs.configs.run_config (default random seed configuration)
 * retail_ranker.features (DEFAULT_MAX_HISTORY_LEN)
 * retail_ranker.models (DCNRanker, PopularityRanker, tensor helpers)
 * retail_ranker.validation (shared ranking/mapping validation helpers)

Design choices:
 * Evaluates each positive test purchase against a fixed-size candidate pool
   (1 positive + ``num_eval_negatives`` sampled in-catalog negatives, default
   99 -> 100 candidates) rather than only the 4 training negatives, preventing
   trivial HitRate@10 == 1.0 scores and mirroring online candidate ranking.
 * Delegates NDCG@K to ``sklearn.metrics.ndcg_score`` and computes tie-aware
   HitRate@K using the matching uniform tie-breaking expectation so tied scores
   (common in the Popularity Baseline) are neither artificially penalized nor
   inflated by column ordering.
 * Reuses ``DCNRanker.encode_context`` once per test purchase before expanding
   across all candidates in the pool to keep CPU evaluation fast.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl
from sklearn.metrics import ndcg_score
import torch
from torch import nn

from configs.configs import EvaluationConfig, run_config
from retail_ranker.features import DEFAULT_MAX_HISTORY_LEN
from retail_ranker.models import (
    DCNRanker,
    PopularityRanker,
    pad_histories_to_tensor,
    series_to_tensor,
    validate_tensor_index_bounds,
)
from retail_ranker.validation import (
    POSITIVE_LABEL,
    validate_int,
    validate_mappings_dict,
    validate_positive_int,
    validate_ranking_dataframe,
    validate_real_number,
)

DEFAULT_EVAL_K = EvaluationConfig.eval_k
DEFAULT_NUM_EVAL_NEGATIVES = EvaluationConfig.num_eval_negatives
DEFAULT_RANDOM_SEED = run_config.default_random_seed
EVAL_CHUNK_SIZE = EvaluationConfig.eval_chunk_size
EVAL_BCE_BATCH_SIZE = EvaluationConfig.eval_bce_batch_size
DEFAULT_MIN_NDCG_LIFT = EvaluationConfig.min_ndcg_lift
PROMOTION_METRIC_NAME = "ndcg_at_k"


@dataclass(frozen=True)
class PromotionDecision:
    """Offline quality-gate outcome deciding the active ``auto`` serving champion."""

    champion_model: Literal["dcn", "popularity"]
    dcn_promoted: bool
    metric_name: str
    dcn_score: float
    popularity_score: float
    lift: float
    min_lift: float


def evaluate_promotion_gate(
    metrics: dict[str, dict[str, float]],
    *,
    min_ndcg_lift: float = DEFAULT_MIN_NDCG_LIFT,
) -> PromotionDecision:
    """Compare DCN against the Popularity baseline to decide model promotion.

    Args:
        metrics: Nested benchmark output from ``evaluate_ranking_models`` containing
            ``"dcn"`` and ``"popularity"`` metric dictionaries.
        min_ndcg_lift: Minimum required NDCG@K improvement (``dcn - popularity``)
            strictly exceeded to promote the DCN model.

    Returns:
        ``PromotionDecision`` indicating whether ``dcn`` is promoted or demoted
        to ``popularity``.

    Raises:
        TypeError: If ``metrics`` or its score fields have invalid types.
        ValueError: If required keys are missing or scores/thresholds are non-finite.
    """
    if not isinstance(metrics, dict):
        raise TypeError(f"metrics must be a dict, got {type(metrics)}")
    validate_real_number(min_ndcg_lift, "min_ndcg_lift")

    for model_key in ("dcn", "popularity"):
        if model_key not in metrics:
            raise ValueError(f"metrics is missing required model key {model_key!r}")
        model_metrics = metrics[model_key]
        if not isinstance(model_metrics, dict):
            raise TypeError(f"metrics[{model_key!r}] must be a dict, got {type(model_metrics)}")
        if PROMOTION_METRIC_NAME not in model_metrics:
            raise ValueError(f"metrics[{model_key!r}] is missing {PROMOTION_METRIC_NAME!r}")
        validate_real_number(model_metrics[PROMOTION_METRIC_NAME], f"metrics[{model_key!r}][{PROMOTION_METRIC_NAME!r}]")

    dcn_score = float(metrics["dcn"][PROMOTION_METRIC_NAME])
    popularity_score = float(metrics["popularity"][PROMOTION_METRIC_NAME])
    min_lift = float(min_ndcg_lift)
    lift = dcn_score - popularity_score
    dcn_promoted = lift > min_lift
    champion_model: Literal["dcn", "popularity"] = "dcn" if dcn_promoted else "popularity"

    return PromotionDecision(
        champion_model=champion_model,
        dcn_promoted=dcn_promoted,
        metric_name=PROMOTION_METRIC_NAME,
        dcn_score=dcn_score,
        popularity_score=popularity_score,
        lift=lift,
        min_lift=min_lift,
    )


def _compute_test_bce_loss(
    dcn_model: DCNRanker,
    test_ranking_df: pl.DataFrame,
    max_history_len: int,
) -> float:
    """Compute mean Binary Cross-Entropy loss of dcn_model over test_ranking_df.

    Args:
        dcn_model: Trained DCNRanker instance.
        test_ranking_df: Validated non-empty test ranking DataFrame.
        max_history_len: History sequence padding length.

    Returns:
        Mean BCEWithLogitsLoss across all rows of test_ranking_df.
    """
    candidate_tensor = series_to_tensor(test_ranking_df["candidate_item_idx"], np.dtype(np.int64), torch.long)
    history_tensor = pad_histories_to_tensor(test_ranking_df, max_history_len)
    country_tensor = series_to_tensor(test_ranking_df["country_idx"], np.dtype(np.int64), torch.long)
    month_tensor = series_to_tensor(test_ranking_df["month"], np.dtype(np.int64), torch.long)
    label_tensor = series_to_tensor(test_ranking_df["label"], np.dtype(np.float32), torch.float32)

    validate_tensor_index_bounds(
        candidate_tensor,
        history_tensor,
        country_tensor,
        dcn_model.config,
        "ranking model evaluation",
    )
    criterion = nn.BCEWithLogitsLoss(reduction="sum")

    was_training = dcn_model.training
    dcn_model.eval()
    total_loss = 0.0
    total_examples = label_tensor.size(0)
    try:
        with torch.no_grad():
            for start in range(0, total_examples, EVAL_BCE_BATCH_SIZE):
                end = min(start + EVAL_BCE_BATCH_SIZE, total_examples)
                logits = dcn_model(
                    candidate_tensor[start:end],
                    history_tensor[start:end],
                    country_tensor[start:end],
                    month_tensor[start:end],
                )
                total_loss += criterion(logits, label_tensor[start:end]).item()
    finally:
        dcn_model.train(was_training)

    return total_loss / total_examples


def _sample_candidate_pools(
    positive_item_indices: np.ndarray,
    catalog_indices: np.ndarray,
    idx_to_pos: dict[int, int],
    num_eval_negatives: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Construct candidate pools [positive, neg_1, ..., neg_m] without replacement.

    Args:
        positive_item_indices: 1D array of positive item indices for a chunk.
        catalog_indices: Sorted 1D array of all valid in-catalog item indices.
        idx_to_pos: Lookup mapping each catalog item index to its position in
            catalog_indices.
        num_eval_negatives: Number of distinct negatives sampled per positive.
        rng: Seeded NumPy random generator.

    Returns:
        2D int64 array of shape (len(positive_item_indices), 1 + num_eval_negatives)
        with the ground-truth positive item in column 0.
    """
    chunk_len = len(positive_item_indices)
    catalog_size = len(catalog_indices)
    candidate_pools = np.empty((chunk_len, 1 + num_eval_negatives), dtype=np.int64)
    candidate_pools[:, 0] = positive_item_indices

    for row_idx, pos_item in enumerate(positive_item_indices):
        pos_catalog_slot = idx_to_pos.get(int(pos_item))
        if pos_catalog_slot is None:
            sampled_slots = rng.choice(catalog_size, size=num_eval_negatives, replace=False)
        else:
            # Draw from [0, catalog_size - 1) and shift indices >= pos_catalog_slot to exclude pos_item cleanly.
            sampled_slots = rng.choice(catalog_size - 1, size=num_eval_negatives, replace=False)
            sampled_slots[sampled_slots >= pos_catalog_slot] += 1
        candidate_pools[row_idx, 1:] = catalog_indices[sampled_slots]

    return candidate_pools


def _compute_tie_aware_hit_rate_sum(scores: np.ndarray, k: int) -> float:
    """Compute the sum of tie-averaged HitRate@K over candidate pools.

    Expects the ground-truth positive item at column 0 of scores. When scores
    are strictly distinct this equals the standard binary top-K indicator; when
    ties straddle rank k, it computes the exact expected hit probability under
    uniform tie-breaking, matching ``sklearn.metrics.ndcg_score``.

    Args:
        scores: 2D float array of shape (batch_size, pool_size) with positive
            at column 0.
        k: Rank cutoff K >= 1.

    Returns:
        Sum of per-example hit probabilities across the batch.

    Raises:
        ValueError: If scores contain NaN or infinite values.
    """
    if not np.isfinite(scores).all():
        raise ValueError("Ranking scores contain non-finite values")
    pos_scores = scores[:, :1]
    neg_scores = scores[:, 1:]
    num_strictly_greater = (neg_scores > pos_scores).sum(axis=1)
    num_tied = (neg_scores == pos_scores).sum(axis=1)
    hit_probs = np.clip((k - num_strictly_greater) / (num_tied + 1.0), 0.0, 1.0)
    return float(hit_probs.sum())


def _score_candidate_pools_dcn(
    dcn_model: DCNRanker,
    candidate_pools: np.ndarray,
    history_chunk: torch.Tensor,
    country_chunk: torch.Tensor,
    month_chunk: torch.Tensor,
) -> np.ndarray:
    """Score candidate pools with DCNRanker using batched target-attention pooling.

    Args:
        dcn_model: Trained DCNRanker instance (already in eval mode).
        candidate_pools: 2D int64 array of shape (chunk_len, pool_size).
        history_chunk: Padded history tensor of shape (chunk_len, max_history_len).
        country_chunk: Country index tensor of shape (chunk_len,).
        month_chunk: Month tensor of shape (chunk_len,).

    Returns:
        2D float32 array of predicted probabilities with shape (chunk_len, pool_size).
    """
    pool_tensor = torch.from_numpy(np.ascontiguousarray(candidate_pools, dtype=np.int64))
    with torch.no_grad():
        logits = dcn_model.score_candidate_pool(pool_tensor, history_chunk, country_chunk, month_chunk)
        return torch.sigmoid(logits).numpy()


def _score_candidate_pools_popularity(
    popularity_ranker: PopularityRanker,
    candidate_pools: np.ndarray,
    country_indices: np.ndarray,
    idx_to_item: dict[int, str],
    idx_to_country: dict[int, str],
) -> np.ndarray:
    """Score candidate pools with PopularityRanker using reverse string mappings.

    Args:
        popularity_ranker: Fitted PopularityRanker instance.
        candidate_pools: 2D int64 array of shape (chunk_len, pool_size).
        country_indices: 1D int64 array of shape (chunk_len,).
        idx_to_item: Reverse mapping from item index to stock_code string.
        idx_to_country: Reverse mapping from country index to country string.

    Returns:
        2D float64 array of popularity scores with shape (chunk_len, pool_size).
    """
    chunk_len, pool_size = candidate_pools.shape
    pop_scores = np.empty((chunk_len, pool_size), dtype=np.float64)
    for row_idx in range(chunk_len):
        country_name = idx_to_country.get(int(country_indices[row_idx]))
        stock_codes = [idx_to_item.get(int(item_idx), "") for item_idx in candidate_pools[row_idx]]
        pop_scores[row_idx] = popularity_ranker.score_candidates(country_name, stock_codes)
    return pop_scores


def evaluate_ranking_models(
    test_ranking_df: pl.DataFrame,
    dcn_model: DCNRanker,
    popularity_ranker: PopularityRanker,
    mappings: dict[str, dict[str, int]],
    k: int = DEFAULT_EVAL_K,
    num_eval_negatives: int = DEFAULT_NUM_EVAL_NEGATIVES,
    max_history_len: int = DEFAULT_MAX_HISTORY_LEN,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, dict[str, float]]:
    """Benchmark DCNRanker against PopularityRanker on test purchases.

    Filters test_ranking_df to positive interactions ("label" == 1) whose
    "candidate_item_idx" belongs to the training item catalog. For each
    positive test purchase, samples num_eval_negatives distinct in-catalog
    negatives deterministically (forming a candidate pool of size
    1 + num_eval_negatives), scores all candidates with both models, and
    computes "hit_rate_at_k" and "ndcg_at_k" (via
    ``sklearn.metrics.ndcg_score(y_true, y_score, k=k)``). Also computes
    overall "bce_loss" of dcn_model on test_ranking_df.

    Args:
        test_ranking_df: Test ranking DataFrame from retail_ranker.features.
        dcn_model: Trained DCNRanker instance.
        popularity_ranker: PopularityRanker fitted on training data.
        mappings: Dict containing "item_to_idx" and "country_to_idx".
        k: Cutoff rank for HitRate@K and NDCG@K. Must be >= 1.
        num_eval_negatives: Number of sampled negatives per positive test item.
            Must satisfy 1 <= num_eval_negatives < len(item_to_idx).
        max_history_len: Sequence length for history padding during inference.
        seed: Random seed for reproducible evaluation candidate pools.

    Returns:
        Nested metrics dictionary:
        {
            "popularity": {"hit_rate_at_k": float, "ndcg_at_k": float},
            "dcn": {"hit_rate_at_k": float, "ndcg_at_k": float, "bce_loss": float},
        }

    Raises:
        TypeError: If any argument has an invalid type.
        ValueError: If k < 1, test_ranking_df has no evaluable positives,
            mappings/indices exceed model vocab bounds, or the item catalog is
            too small for num_eval_negatives.
    """
    validate_ranking_dataframe(test_ranking_df, "ranking model evaluation")
    if not isinstance(dcn_model, DCNRanker):
        raise TypeError(f"Expected a DCNRanker for dcn_model, got {type(dcn_model)}")
    if not isinstance(popularity_ranker, PopularityRanker):
        raise TypeError(f"Expected a PopularityRanker for popularity_ranker, got {type(popularity_ranker)}")
    validate_mappings_dict(mappings, require_unique_indices=True)
    validate_positive_int(k, "k")
    validate_positive_int(num_eval_negatives, "num_eval_negatives")
    validate_positive_int(max_history_len, "max_history_len")
    validate_int(seed, "seed")

    item_to_idx = mappings["item_to_idx"]
    country_to_idx = mappings["country_to_idx"]
    max_mapped_item = max(item_to_idx.values(), default=0)
    if max_mapped_item > dcn_model.config.num_items:
        raise ValueError(
            f"item_to_idx max index ({max_mapped_item}) exceeds dcn_model.config.num_items "
            f"({dcn_model.config.num_items})"
        )
    max_mapped_country = max(country_to_idx.values(), default=0)
    if max_mapped_country > dcn_model.config.num_countries:
        raise ValueError(
            f"country_to_idx max index ({max_mapped_country}) exceeds dcn_model.config.num_countries "
            f"({dcn_model.config.num_countries})"
        )

    idx_to_item = {idx: code for code, idx in item_to_idx.items()}
    idx_to_country = {idx: country for country, idx in country_to_idx.items()}

    catalog_indices = np.array(sorted(idx_to_item.keys()), dtype=np.int64)
    if len(catalog_indices) <= num_eval_negatives:
        raise ValueError(
            f"Item catalog size ({len(catalog_indices)}) must be strictly greater than "
            f"num_eval_negatives ({num_eval_negatives})"
        )
    idx_to_pos = {int(idx): slot for slot, idx in enumerate(catalog_indices)}

    max_test_candidate = int(test_ranking_df["candidate_item_idx"].max())
    if max_test_candidate > dcn_model.config.num_items:
        raise ValueError(
            f"candidate_item_idx ({max_test_candidate}) exceeds dcn_model.config.num_items "
            f"({dcn_model.config.num_items}) for ranking model evaluation"
        )
    max_test_country = int(test_ranking_df["country_idx"].max())
    if max_test_country > dcn_model.config.num_countries:
        raise ValueError(
            f"country_idx ({max_test_country}) exceeds dcn_model.config.num_countries "
            f"({dcn_model.config.num_countries}) for ranking model evaluation"
        )

    positives_df = test_ranking_df.filter(
        (pl.col("label") == POSITIVE_LABEL) & pl.col("candidate_item_idx").is_in(catalog_indices.tolist())
    )
    if positives_df.is_empty():
        raise ValueError("test_ranking_df contains no evaluable positive in-catalog interactions")

    dcn_bce_loss = _compute_test_bce_loss(dcn_model, test_ranking_df, max_history_len)

    positive_items = positives_df["candidate_item_idx"].cast(pl.Int64).to_numpy()
    positive_countries = positives_df["country_idx"].cast(pl.Int64).to_numpy()
    positive_histories = pad_histories_to_tensor(positives_df, max_history_len)
    positive_country_tensor = series_to_tensor(positives_df["country_idx"], np.dtype(np.int64), torch.long)
    positive_month_tensor = series_to_tensor(positives_df["month"], np.dtype(np.int64), torch.long)

    total_positives = len(positive_items)
    pool_size = 1 + num_eval_negatives
    rng = np.random.default_rng(seed)

    pop_hit_sum = 0.0
    pop_ndcg_sum = 0.0
    dcn_hit_sum = 0.0
    dcn_ndcg_sum = 0.0

    was_training = dcn_model.training
    dcn_model.eval()
    try:
        for start in range(0, total_positives, EVAL_CHUNK_SIZE):
            end = min(start + EVAL_CHUNK_SIZE, total_positives)
            chunk_len = end - start

            candidate_pools = _sample_candidate_pools(
                positive_items[start:end],
                catalog_indices,
                idx_to_pos,
                num_eval_negatives,
                rng,
            )
            dcn_scores = _score_candidate_pools_dcn(
                dcn_model,
                candidate_pools,
                positive_histories[start:end],
                positive_country_tensor[start:end],
                positive_month_tensor[start:end],
            )
            pop_scores = _score_candidate_pools_popularity(
                popularity_ranker,
                candidate_pools,
                positive_countries[start:end],
                idx_to_item,
                idx_to_country,
            )

            y_true = np.zeros((chunk_len, pool_size), dtype=np.int8)
            y_true[:, 0] = 1

            pop_hit_sum += _compute_tie_aware_hit_rate_sum(pop_scores, k)
            pop_ndcg_sum += float(ndcg_score(y_true, pop_scores, k=k)) * chunk_len
            dcn_hit_sum += _compute_tie_aware_hit_rate_sum(dcn_scores, k)
            dcn_ndcg_sum += float(ndcg_score(y_true, dcn_scores, k=k)) * chunk_len
    finally:
        dcn_model.train(was_training)

    return {
        "popularity": {
            "hit_rate_at_k": pop_hit_sum / total_positives,
            "ndcg_at_k": pop_ndcg_sum / total_positives,
        },
        "dcn": {
            "hit_rate_at_k": dcn_hit_sum / total_positives,
            "ndcg_at_k": dcn_ndcg_sum / total_positives,
            "bce_loss": dcn_bce_loss,
        },
    }
