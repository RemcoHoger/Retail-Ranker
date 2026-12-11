"""Pure Python inference engine and artifact loader for candidate ranking.

This module deliberately avoids importing FastAPI or Starlette so model loading,
customer history lookup, feature encoding, and candidate scoring remain clean,
framework-agnostic, and fast to unit test.

Dependencies:
    - polars (reading ``popularity.parquet`` and ``customer_histories.parquet``)
    - torch (CPU inference via ``DCNRanker.score_candidate_pool``)
    - retail_ranker.features (serving artifact filenames & ``DEFAULT_MAX_HISTORY_LEN``)
    - retail_ranker.models (``DCNRanker``, ``PopularityRanker``, ``load_model_artifact``)
    - retail_ranker.validation (``PAD_UNK_IDX`` and input validation helpers)

Design choices:
    - Unseen candidate stock codes (absent from ``item_to_idx``) receive a
      deterministic score of ``0.0`` in ``_score_with_dcn`` (matching
      ``PopularityRanker``) instead of passing ``PAD_UNK_IDX`` (0) through
      ``DCNRanker``. Because the frozen zero embedding produces a neutral
      logit near ``0.0`` (``sigmoid(0) ~= 0.50``), scoring OOV candidates via
      the network would let unknown/invalid SKUs outrank known catalog items.
    - Keeping the serving stack lightweight without a text-embedding content
      tower over item ``description`` is an intentional tradeoff; true item
      cold-start via content features is deferred to a future iteration.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import polars as pl
import torch

from configs.configs import PathsConfig
from retail_ranker.api.schemas import (
    STRATEGY_AUTO,
    STRATEGY_POPULARITY,
    ModelUsed,
    RankingStrategy,
)
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    DEFAULT_MAX_HISTORY_LEN,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from retail_ranker.models import (
    MODEL_ARTIFACT_FILENAME,
    DCNRanker,
    PopularityRanker,
    load_model_artifact,
)
from retail_ranker.validation import (
    PAD_UNK_IDX,
    validate_artifacts_dir,
    validate_dataframe,
    validate_mappings_dict,
    validate_positive_int,
)

HISTORY_STORE_REQUIRED_COLUMNS = frozenset({"customer_id", "history_item_indices"})


class CustomerHistoryStore:
    """In-memory customer purchase history lookup backed by Parquet.

    Abstracting this lookup behind a small class keeps ``serving.py`` decoupled
    from storage so the backend can later be swapped to Redis or Postgres
    without modifying routes or model inference code.
    """

    def __init__(self, histories: dict[int, list[int]]) -> None:
        """Initialize the store from a mapping of customer IDs to item index lists.

        Args:
            histories: Mapping from integer ``customer_id`` to non-empty
                lists of positive item indices.
        """
        self._histories = histories

    @classmethod
    def from_parquet(cls, path: Path, *, max_item_idx: int) -> "CustomerHistoryStore":
        """Load and validate customer purchase histories from a Parquet file.

        Histories containing only ``PAD_UNK_IDX`` (0) tokens are omitted so
        those customers are treated as cold-start at serving time.

        Args:
            path: Path to ``customer_histories.parquet``.
            max_item_idx: Maximum valid item embedding index (``config.num_items``).

        Returns:
            Populated ``CustomerHistoryStore`` instance.

        Raises:
            FileNotFoundError: If ``path`` does not exist or is not a file.
            TypeError: If ``customer_id`` does not have an integer dtype or
                ``history_item_indices`` does not have a List-of-integer dtype.
            ValueError: If required columns are missing, nulls exist, or any
                index falls outside ``[0, max_item_idx]``.
        """
        if not path.is_file():
            raise FileNotFoundError(f"Customer histories artifact not found: {path}")

        df = pl.read_parquet(path)
        validate_dataframe(df, HISTORY_STORE_REQUIRED_COLUMNS, "customer histories store", allow_empty=True)

        customer_id_dtype = df.schema["customer_id"]
        if not customer_id_dtype.is_integer():
            raise TypeError(
                f'Column "customer_id" must have an integer dtype for customer histories store, got {customer_id_dtype}'
            )

        history_dtype = df.schema["history_item_indices"]
        if not isinstance(history_dtype, pl.List) or not history_dtype.inner.is_integer():
            raise TypeError(
                'Column "history_item_indices" must have a List of integer dtype for customer histories store, '
                f"got {history_dtype}"
            )

        histories: dict[int, list[int]] = {}
        for customer_id, raw_history in df.select(["customer_id", "history_item_indices"]).iter_rows():
            if customer_id is None or raw_history is None:
                raise ValueError("customer_histories artifact contains null customer_id or history_item_indices")
            cleaned_history: list[int] = []
            for item_idx in raw_history:
                if item_idx is None:
                    raise ValueError("customer_histories artifact contains null item index")
                idx_int = int(item_idx)
                if idx_int < PAD_UNK_IDX or idx_int > max_item_idx:
                    raise ValueError(
                        f"History item index {idx_int} outside valid range [{PAD_UNK_IDX}, {max_item_idx}]"
                    )
                cleaned_history.append(idx_int)

            if any(idx != PAD_UNK_IDX for idx in cleaned_history):
                histories[int(customer_id)] = cleaned_history

        return cls(histories)

    def get(self, customer_id: int | None) -> list[int] | None:
        """Look up a customer's purchase history indices, or ``None`` if cold-start."""
        if customer_id is None:
            return None
        return self._histories.get(customer_id)

    def __len__(self) -> int:
        """Return the number of returning customers with non-empty histories."""
        return len(self._histories)


@dataclass(frozen=True)
class ServingBundle:
    """Immutable snapshot of all artifacts required for online candidate ranking."""

    dcn_model: DCNRanker
    popularity_ranker: PopularityRanker
    item_to_idx: dict[str, int]
    country_to_idx: dict[str, int]
    history_store: CustomerHistoryStore
    max_history_len: int = DEFAULT_MAX_HISTORY_LEN
    dcn_promoted: bool = True


@dataclass(frozen=True)
class RankingResult:
    """Domain result returned by ``rank_candidates`` prior to HTTP serialization."""

    ranked_items: list[tuple[str, float]]
    model_used: ModelUsed
    is_cold_start: bool
    num_candidates: int
    num_unknown_candidates: int


def _load_dcn_promoted(artifacts_dir: Path) -> bool:
    """Read the offline promotion-gate flag from ``promotion.json``, defaulting to ``True`` if absent."""
    promotion_path = artifacts_dir / PathsConfig.promotion_artifact_filename
    if not promotion_path.is_file():
        return True
    try:
        payload = json.loads(promotion_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in promotion artifact: {promotion_path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("dcn_promoted"), bool):
        raise ValueError(f"promotion artifact must be a JSON object with boolean 'dcn_promoted': {promotion_path}")
    return payload["dcn_promoted"]


def load_serving_bundle(
    artifacts_dir: str | Path,
    max_history_len: int = DEFAULT_MAX_HISTORY_LEN,
) -> ServingBundle:
    """Load and cross-validate all serving artifacts from ``artifacts_dir``.

    Args:
        artifacts_dir: Directory containing ``dcn_model.pt``, ``mappings.json``,
            ``popularity.parquet``, and ``customer_histories.parquet``.
        max_history_len: Sequence padding length matching offline training.

    Returns:
        Validated immutable ``ServingBundle`` ready for inference.

    Raises:
        FileNotFoundError: If any required artifact file is missing.
        ValueError: If mappings, model config, or histories fail validation or
            have mismatched index bounds.
    """
    base_dir = validate_artifacts_dir(artifacts_dir)
    validate_positive_int(max_history_len, "max_history_len")

    dcn_model = load_model_artifact(base_dir / MODEL_ARTIFACT_FILENAME)

    mappings_path = base_dir / MAPPINGS_ARTIFACT_FILENAME
    if not mappings_path.is_file():
        raise FileNotFoundError(f"Mappings artifact not found: {mappings_path}")
    mappings = json.loads(mappings_path.read_text(encoding="utf-8"))
    validate_mappings_dict(mappings, require_unique_indices=True)

    item_to_idx: dict[str, int] = mappings["item_to_idx"]
    country_to_idx: dict[str, int] = mappings["country_to_idx"]
    max_mapped_item = max(item_to_idx.values(), default=0)
    if max_mapped_item > dcn_model.config.num_items:
        raise ValueError(
            f"item_to_idx max index ({max_mapped_item}) exceeds model config.num_items ({dcn_model.config.num_items})"
        )
    max_mapped_country = max(country_to_idx.values(), default=0)
    if max_mapped_country > dcn_model.config.num_countries:
        raise ValueError(
            f"country_to_idx max index ({max_mapped_country}) exceeds "
            f"model config.num_countries ({dcn_model.config.num_countries})"
        )

    popularity_path = base_dir / POPULARITY_ARTIFACT_FILENAME
    if not popularity_path.is_file():
        raise FileNotFoundError(f"Popularity artifact not found: {popularity_path}")
    popularity_ranker = PopularityRanker(pl.read_parquet(popularity_path))

    history_store = CustomerHistoryStore.from_parquet(
        base_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
        max_item_idx=dcn_model.config.num_items,
    )
    dcn_promoted = _load_dcn_promoted(base_dir)

    return ServingBundle(
        dcn_model=dcn_model,
        popularity_ranker=popularity_ranker,
        item_to_idx=item_to_idx,
        country_to_idx=country_to_idx,
        history_store=history_store,
        max_history_len=max_history_len,
        dcn_promoted=dcn_promoted,
    )


def _build_padded_history_tensor(history: list[int] | None, max_history_len: int) -> torch.Tensor:
    """Truncate/right-pad a single customer's history into a (1, max_history_len) Long tensor."""
    tokens = history[-max_history_len:] if history else [PAD_UNK_IDX]
    padded = tokens + [PAD_UNK_IDX] * (max_history_len - len(tokens))
    return torch.tensor([padded], dtype=torch.long)


def _score_with_dcn(
    bundle: ServingBundle,
    candidate_stock_codes: Sequence[str],
    history: list[int] | None,
    country: str | None,
    month: int | None,
) -> list[tuple[str, float]]:
    """Score candidate stock codes with ``DCNRanker.score_candidate_pool`` and sort descending.

    Unseen candidate stock codes (absent from ``bundle.item_to_idx``) are
    assigned ``0.0`` directly rather than passed as ``PAD_UNK_IDX``.
    """
    scores = [0.0] * len(candidate_stock_codes)
    known_positions = [idx for idx, code in enumerate(candidate_stock_codes) if code in bundle.item_to_idx]

    if known_positions:
        known_indices = [bundle.item_to_idx[candidate_stock_codes[pos]] for pos in known_positions]
        candidate_tensor = torch.tensor([known_indices], dtype=torch.long)
        history_tensor = _build_padded_history_tensor(history, bundle.max_history_len)
        country_idx = bundle.country_to_idx.get(country, PAD_UNK_IDX) if country is not None else PAD_UNK_IDX
        country_tensor = torch.tensor([country_idx], dtype=torch.long)
        month_tensor = torch.tensor([PAD_UNK_IDX if month is None else month], dtype=torch.long)

        with torch.no_grad():
            logits = bundle.dcn_model.score_candidate_pool(
                candidate_tensor,
                history_tensor,
                country_tensor,
                month_tensor,
            )
            known_scores: list[float] = torch.sigmoid(logits).squeeze(0).tolist()

        for pos, score in zip(known_positions, known_scores):
            scores[pos] = score

    return sorted(zip(candidate_stock_codes, scores), key=lambda pair: pair[1], reverse=True)


def rank_candidates(
    bundle: ServingBundle,
    candidate_stock_codes: Sequence[str],
    *,
    customer_id: int | None = None,
    country: str | None = None,
    month: int | None = None,
    top_k: int | None = None,
    strategy: RankingStrategy = STRATEGY_AUTO,
) -> RankingResult:
    """Route and rank candidate stock codes using DCNRanker or PopularityRanker.

    Under ``strategy="auto"``, cold-start customers (``customer_id`` is ``None``
    or absent from ``bundle.history_store``) fall back to ``PopularityRanker``,
    while returning customers are scored by ``DCNRanker``.

    Args:
        bundle: Loaded ``ServingBundle`` containing models, mappings, and histories.
        candidate_stock_codes: Non-empty sequence of candidate stock codes.
        customer_id: Optional customer ID for history lookup.
        country: Optional country name; falls back to global/PAD_UNK_IDX when
            missing or unseen.
        month: Optional calendar month (1..12); maps to ``PAD_UNK_IDX`` (0) when None.
        top_k: Optional cutoff truncating the returned ranked list.
        strategy: Routing policy (``"auto"``, ``"dcn"``, or ``"popularity"``).

    Returns:
        ``RankingResult`` containing sorted ``(stock_code, score)`` pairs and
        routing/OOV metadata.
    """
    history = bundle.history_store.get(customer_id)
    is_cold_start = history is None
    num_unknown_candidates = sum(1 for code in candidate_stock_codes if code not in bundle.item_to_idx)

    use_popularity = strategy == STRATEGY_POPULARITY or (
        strategy == STRATEGY_AUTO and (is_cold_start or not bundle.dcn_promoted)
    )
    if use_popularity:
        model_used: ModelUsed = "popularity"
        ranked = bundle.popularity_ranker.rank_candidates(country, candidate_stock_codes)
    else:
        model_used = "dcn"
        ranked = _score_with_dcn(bundle, candidate_stock_codes, history, country, month)

    if top_k is not None:
        ranked = ranked[:top_k]

    return RankingResult(
        ranked_items=ranked,
        model_used=model_used,
        is_cold_start=is_cold_start,
        num_candidates=len(candidate_stock_codes),
        num_unknown_candidates=num_unknown_candidates,
    )
