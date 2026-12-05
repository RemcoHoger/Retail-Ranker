"""Candidate ranking model definitions, tensor helpers, and artifact I/O.

This module defines the Popularity Baseline and the CPU-optimized PyTorch Deep
& Cross Network (DCN) candidate ranker, along with Polars-to-tensor conversion
helpers and checkpoint serialization for online FastAPI serving.

The components:
 * ``PopularityRanker``: wraps the per-country/global popularity table from
   ``retail_ranker.features`` for offline benchmarking and cold-start fallback.
 * ``DCNConfig``, ``CrossLayer``, and ``DCNRanker``: lightweight PyTorch DCN
   combining trainable item/country/month embeddings, configurable purchase
   history pooling (scaled dot-product target attention by default, or masked
   mean pooling), parallel Cross and Deep (MLP) branches, and a binary
   classification logit head.
 * ``save_model_artifact`` and ``load_model_artifact``: persist and reload
   ``dcn_model.pt`` (architecture config + weights) safely with
   ``weights_only=True`` on CPU.

Dependencies:
 * torch (CPU-only build to keep training fast and Docker images compact)
 * numpy (contiguous tensor conversion)
 * polars (reading popularity tables and vectorized history padding)
 * retail_ranker.features (shared schema constants)
 * retail_ranker.validation (shared input validation helpers)

Design choices:
 * Intentionally free of MLflow and scikit-learn imports so online serving
   services can import ``retail_ranker.models`` without offline tracking or
   evaluation dependencies.
 * History aggregation is configurable via ``DCNConfig.history_aggregation``:
   ``"target_attention"`` (default, DIN-style candidate-conditioned scaled
   dot-product attention) or ``"mean"`` (masked mean pooling). Both ignore
   PAD_UNK_IDX (0) tokens and yield an exact zero vector (without NaNs) for
   cold-start customers.
 * Parallel Cross and Deep branches operate on the concatenated
   [candidate_item, pooled_history, country, month] input vector so explicit
   bounded-degree feature interactions are learned alongside non-linear MLP
   representations.
 * ``save_model_artifact`` stores both state_dict and serialized DCNConfig in a
   single checkpoint so online serving reconstructs the exact model dimensions
   without hardcoding hyperparameters.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from configs.configs import ModelConfig, PathsConfig
from retail_ranker.features import GLOBAL_COUNTRY_KEY
from retail_ranker.validation import (
    NUM_MONTHS,
    PAD_UNK_IDX,
    validate_dataframe,
    validate_positive_int,
    validate_real_number,
)

DEFAULT_ITEM_EMB_DIM = ModelConfig.item_emb_dim
DEFAULT_COUNTRY_EMB_DIM = ModelConfig.country_emb_dim
DEFAULT_MONTH_EMB_DIM = ModelConfig.month_emb_dim
DEFAULT_NUM_CROSS_LAYERS = ModelConfig.num_cross_layers
DEFAULT_MLP_HIDDEN_DIMS = ModelConfig.mlp_hidden_dims
DEFAULT_DROPOUT = ModelConfig.dropout
HISTORY_AGGREGATION_TARGET_ATTENTION = "target_attention"
HISTORY_AGGREGATION_MEAN = "mean"
VALID_HISTORY_AGGREGATIONS = frozenset({HISTORY_AGGREGATION_TARGET_ATTENTION, HISTORY_AGGREGATION_MEAN})
DEFAULT_HISTORY_AGGREGATION = ModelConfig.history_aggregation

MODEL_ARTIFACT_FILENAME = PathsConfig.model_artifact_filename
UNSPECIFIED_COUNTRY = "Unspecified"
POPULARITY_REQUIRED_COLUMNS = frozenset({"country", "stock_code", "popularity_score"})


@dataclass(frozen=True)
class DCNConfig:
    """Immutable architecture configuration for DCNRanker.

    Attributes:
        num_items: Number of in-catalog items (excluding PAD_UNK_IDX = 0).
        num_countries: Number of known countries (excluding PAD_UNK_IDX = 0).
        item_emb_dim: Embedding dimension shared by candidate items and
            historical purchase items.
        country_emb_dim: Embedding dimension for "country_idx".
        month_emb_dim: Embedding dimension for "month" (1..12, 0 reserved).
        num_cross_layers: Number of stacked CrossLayer blocks.
        mlp_hidden_dims: Tuple of hidden layer widths for the Deep MLP branch.
        dropout: Dropout probability applied after each MLP hidden activation.
        history_aggregation: History pooling method: "target_attention"
            (default, scaled dot-product candidate attention) or "mean"
            (masked mean pooling).
    """

    num_items: int
    num_countries: int
    item_emb_dim: int = DEFAULT_ITEM_EMB_DIM
    country_emb_dim: int = DEFAULT_COUNTRY_EMB_DIM
    month_emb_dim: int = DEFAULT_MONTH_EMB_DIM
    num_cross_layers: int = DEFAULT_NUM_CROSS_LAYERS
    mlp_hidden_dims: tuple[int, ...] = DEFAULT_MLP_HIDDEN_DIMS
    dropout: float = DEFAULT_DROPOUT
    history_aggregation: str = DEFAULT_HISTORY_AGGREGATION


DCN_CONFIG_FIELD_NAMES = frozenset(field.name for field in fields(DCNConfig))


def validate_dcn_config(config: DCNConfig) -> None:
    """Validate all vocabulary sizes, layer dimensions, and dropout in a DCNConfig.

    Args:
        config: Candidate DCNConfig instance.

    Raises:
        TypeError: If config is not a DCNConfig or contains non-numeric fields.
        ValueError: If any vocabulary size, dimension, layer count, or dropout
            is invalid.
    """
    if not isinstance(config, DCNConfig):
        raise TypeError(f"Expected a DCNConfig, got {type(config)}")

    validate_positive_int(config.num_items, "num_items")
    validate_positive_int(config.num_countries, "num_countries")
    validate_positive_int(config.item_emb_dim, "item_emb_dim")
    validate_positive_int(config.country_emb_dim, "country_emb_dim")
    validate_positive_int(config.month_emb_dim, "month_emb_dim")
    validate_positive_int(config.num_cross_layers, "num_cross_layers")

    if isinstance(config.mlp_hidden_dims, (str, bytes)) or not isinstance(config.mlp_hidden_dims, Sequence):
        raise TypeError(f"mlp_hidden_dims must be a sequence of ints, got {type(config.mlp_hidden_dims)}")
    if not config.mlp_hidden_dims:
        raise ValueError("mlp_hidden_dims must contain at least one hidden layer width")
    for hidden_dim in config.mlp_hidden_dims:
        validate_positive_int(hidden_dim, "mlp_hidden_dims element")

    validate_real_number(config.dropout, "dropout")
    if not (0.0 <= config.dropout < 1.0):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {config.dropout}")

    if not isinstance(config.history_aggregation, str):
        raise TypeError(f"history_aggregation must be a str, got {type(config.history_aggregation)}")
    if config.history_aggregation not in VALID_HISTORY_AGGREGATIONS:
        raise ValueError(
            f"history_aggregation must be one of {sorted(VALID_HISTORY_AGGREGATIONS)}, "
            f"got {config.history_aggregation!r}"
        )


def validate_tensor_index_bounds(
    candidate_tensor: torch.Tensor,
    history_tensor: torch.Tensor,
    country_tensor: torch.Tensor,
    config: DCNConfig,
    context: str,
) -> None:
    """Ensure integer index tensors fit within the DCNConfig embedding tables.

    Empty tensors are vacuously valid and skipped without raising reduction
    errors. Non-empty tensors must have all entries within
    ``[PAD_UNK_IDX, max_allowed]``.

    Args:
        candidate_tensor: Long tensor of candidate item indices.
        history_tensor: 2D Long tensor of padded historical item indices.
        country_tensor: Long tensor of country indices.
        config: Target DCNConfig specifying embedding vocabulary upper bounds.
        context: Short operation name included in error messages.

    Raises:
        ValueError: If any item or country index is negative or exceeds
            config's vocab bounds.
    """
    tensor_bounds = (
        ("candidate_item_idx", candidate_tensor, config.num_items, "config.num_items"),
        ("history_item_indices value", history_tensor, config.num_items, "config.num_items"),
        ("country_idx", country_tensor, config.num_countries, "config.num_countries"),
    )
    for field_name, tensor, max_allowed, bound_name in tensor_bounds:
        if tensor.numel() == 0:
            continue
        min_val = int(tensor.min().item())
        if min_val < PAD_UNK_IDX:
            raise ValueError(f"{field_name} ({min_val}) must be >= {PAD_UNK_IDX} for {context}")
        max_val = int(tensor.max().item())
        if max_val > max_allowed:
            raise ValueError(f"{field_name} ({max_val}) exceeds {bound_name} ({max_allowed}) for {context}")


def series_to_tensor(series: pl.Series, np_dtype: np.dtype, torch_dtype: torch.dtype) -> torch.Tensor:
    """Convert a Polars Series into a contiguous writable CPU PyTorch tensor.

    Args:
        series: Source Polars Series.
        np_dtype: Target NumPy dtype for the buffer.
        torch_dtype: Target PyTorch tensor dtype.

    Returns:
        Contiguous CPU PyTorch tensor with the requested dtype.
    """
    array = series.to_numpy()
    if array.dtype != np_dtype or not array.flags.writeable or not array.flags.c_contiguous:
        array = np.array(array, dtype=np_dtype, copy=True)
    return torch.from_numpy(array).to(dtype=torch_dtype)


def pad_histories_to_tensor(df: pl.DataFrame, max_history_len: int) -> torch.Tensor:
    """Truncate/right-pad "history_item_indices" lists into a 2D Long tensor.

    Keeps the most recent max_history_len tokens when a sequence exceeds
    max_history_len and right-pads shorter sequences with PAD_UNK_IDX (0)
    directly in Polars to avoid per-row Python loops over millions of rows.

    Args:
        df: Polars DataFrame containing a "history_item_indices" list column.
        max_history_len: Target fixed sequence length.

    Returns:
        Long tensor of shape (len(df), max_history_len).
    """
    pad_list = pl.lit([PAD_UNK_IDX] * max_history_len, dtype=pl.List(pl.Int64))
    padded_array = (
        df.select(
            pl.col("history_item_indices")
            .cast(pl.List(pl.Int64))
            .list.tail(max_history_len)
            .list.concat(pad_list)
            .list.slice(0, max_history_len)
            .list.to_array(max_history_len)
        )
        .to_series()
        .to_numpy()
    )
    if padded_array.dtype != np.int64 or not padded_array.flags.writeable or not padded_array.flags.c_contiguous:
        padded_array = np.array(padded_array, dtype=np.int64, copy=True)
    return torch.from_numpy(padded_array)


class PopularityRanker:
    """Per-country popularity scorer with global fallback for cold-start serving.

    Consumes the "popularity.parquet" DataFrame produced by
    ``retail_ranker.features.build_popularity_baseline`` and scores arbitrary
    candidate "stock_code" lists using the requested country's normalized
    popularity table, falling back to GLOBAL_COUNTRY_KEY ("__GLOBAL__")
    when the country is missing or unseen, and returning 0.0 for unseen items.
    """

    def __init__(self, popularity_df: pl.DataFrame) -> None:
        """Initialize fast lookup tables from a popularity DataFrame.

        Args:
            popularity_df: Polars DataFrame containing "country" (Utf8),
                "stock_code" (Utf8), and "popularity_score" (Float64).

        Raises:
            TypeError: If popularity_df is not a polars.DataFrame or any score
                is non-numeric.
            ValueError: If required columns are missing, popularity_df is
                empty, or any score is null or non-finite.
        """
        validate_dataframe(popularity_df, POPULARITY_REQUIRED_COLUMNS, "popularity ranker", allow_empty=False)

        country_scores: dict[str, dict[str, float]] = {}
        for country, stock_code, score in popularity_df.select(
            ["country", "stock_code", "popularity_score"]
        ).iter_rows():
            if country is None or stock_code is None or score is None:
                raise ValueError("popularity_df contains null values in required columns")
            validate_real_number(score, "popularity_score")
            country_key = str(country)
            if country_key not in country_scores:
                country_scores[country_key] = {}
            country_scores[country_key][str(stock_code)] = float(score)

        self._country_scores = country_scores
        self._global_scores = country_scores.get(GLOBAL_COUNTRY_KEY, {})

    def _resolve_country_table(self, country: str | None) -> dict[str, float]:
        """Select the country-specific score table or fall back to global scores.

        Args:
            country: Requested country name, or None.

        Returns:
            Dictionary mapping stock_code strings to normalized popularity scores.
        """
        if country is not None and not isinstance(country, str):
            raise TypeError(f"country must be a str or None, got {type(country)}")
        if country is None or country == UNSPECIFIED_COUNTRY or country not in self._country_scores:
            return self._global_scores
        return self._country_scores[country]

    def score_candidates(
        self,
        country: str | None,
        candidate_stock_codes: Sequence[str],
    ) -> list[float]:
        """Score a sequence of candidate stock codes for a given country.

        Uses the country-specific lookup when available and falls back to the
        "__GLOBAL__" popularity table for None, "Unspecified", or unseen
        countries. Items absent from the active table receive 0.0.

        Args:
            country: Country name for the request, or None.
            candidate_stock_codes: Ordered sequence of candidate stock codes.

        Returns:
            List of float popularity scores aligned with candidate_stock_codes.
        """
        if isinstance(candidate_stock_codes, (str, bytes)) or not isinstance(candidate_stock_codes, Sequence):
            raise TypeError(
                f"candidate_stock_codes must be a sequence of stock codes, got {type(candidate_stock_codes)}"
            )
        score_table = self._resolve_country_table(country)
        return [score_table.get(stock_code, 0.0) for stock_code in candidate_stock_codes]

    def rank_candidates(
        self,
        country: str | None,
        candidate_stock_codes: Sequence[str],
    ) -> list[tuple[str, float]]:
        """Rank candidate stock codes from highest to lowest popularity score.

        Ties preserve input order via Python's stable Timsort.

        Args:
            country: Country name for the request, or None.
            candidate_stock_codes: Sequence of candidate stock codes to rank.

        Returns:
            List of (stock_code, score) tuples sorted descending by score.
        """
        scores = self.score_candidates(country, candidate_stock_codes)
        return sorted(zip(candidate_stock_codes, scores), key=lambda pair: pair[1], reverse=True)


class CrossLayer(nn.Module):
    """Single residual feature-crossing layer for a Deep & Cross Network.

    Computes x_{l+1} = x_0 * (W_l x_l + b_l) + x_l using element-wise
    multiplication between the original concatenated input x_0 and a learned
    linear projection of x_l, capturing explicit higher-order feature
    interactions with a small parameter footprint.
    """

    def __init__(self, input_dim: int) -> None:
        """Initialize the linear projection for a cross layer.

        Args:
            input_dim: Dimensionality of x_0 and x_l. Must be >= 1.

        Raises:
            TypeError: If input_dim is not an int.
            ValueError: If input_dim < 1.
        """
        super().__init__()
        validate_positive_int(input_dim, "input_dim")
        self.linear = nn.Linear(input_dim, input_dim)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        """Apply one cross-layer transformation.

        Args:
            x0: Initial concatenated feature tensor of shape (batch, input_dim).
            xl: Previous cross-layer output of shape (batch, input_dim).

        Returns:
            Tensor of shape (batch, input_dim).
        """
        return x0 * self.linear(xl) + xl


class DCNRanker(nn.Module):
    """Deep & Cross Network candidate ranker with mean-pooled purchase history.

    Embeds candidate_item_idx and history_item_indices in a shared item
    embedding space (with padding_idx=PAD_UNK_IDX), computes a masked mean
    pool over history_item_indices, concatenates country and month embeddings,
    and processes the combined vector through parallel Cross and Deep (MLP)
    branches into a single binary logit.
    """

    def __init__(self, config: DCNConfig) -> None:
        """Construct embedding layers, Cross network, Deep MLP, and head.

        Args:
            config: Validated DCNConfig specifying vocabulary sizes and
                network dimensions.

        Raises:
            TypeError: If config is invalid or contains non-numeric fields.
            ValueError: If vocabulary sizes, dimensions, or dropout are invalid.
        """
        super().__init__()
        validate_dcn_config(config)
        self.config = replace(config, mlp_hidden_dims=tuple(config.mlp_hidden_dims))

        self.item_embedding = nn.Embedding(
            num_embeddings=config.num_items + 1,
            embedding_dim=config.item_emb_dim,
            padding_idx=PAD_UNK_IDX,
        )
        self.country_embedding = nn.Embedding(
            num_embeddings=config.num_countries + 1,
            embedding_dim=config.country_emb_dim,
            padding_idx=PAD_UNK_IDX,
        )
        self.month_embedding = nn.Embedding(
            num_embeddings=NUM_MONTHS + 1,
            embedding_dim=config.month_emb_dim,
            padding_idx=PAD_UNK_IDX,
        )

        input_dim = (2 * config.item_emb_dim) + config.country_emb_dim + config.month_emb_dim
        self.cross_layers = nn.ModuleList([CrossLayer(input_dim) for _ in range(config.num_cross_layers)])

        mlp_layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in config.mlp_hidden_dims:
            mlp_layers.append(nn.Linear(prev_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(config.dropout))
            prev_dim = hidden_dim
        self.deep_network = nn.Sequential(*mlp_layers)

        self.output_head = nn.Linear(input_dim + prev_dim, 1)

    def _pool_history_mean(self, history_item_indices: torch.Tensor) -> torch.Tensor:
        """Compute masked mean pooling over purchase history item embeddings.

        Args:
            history_item_indices: Long tensor of shape (batch, seq_len).

        Returns:
            Float tensor of mean-pooled history embeddings with shape
            (batch, item_emb_dim).
        """
        history_emb = self.item_embedding(history_item_indices)
        valid_mask = (history_item_indices != PAD_UNK_IDX).unsqueeze(-1).to(history_emb.dtype)
        # Clamping empty-mask denominators to 1.0 yields an exact zero vector for cold-start customers.
        valid_counts = valid_mask.sum(dim=1).clamp(min=1.0)
        return (history_emb * valid_mask).sum(dim=1) / valid_counts

    def _pool_history_target_attention(
        self,
        query_emb: torch.Tensor,
        history_item_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scaled dot-product target attention over purchase history.

        Weights each valid historical item embedding by its scaled dot-product
        similarity to the candidate query embedding (DIN-style target
        attention). Cold-start rows (all ``PAD_UNK_IDX``) yield an exact zero
        vector with finite gradients.

        Args:
            query_emb: Float tensor of candidate item embeddings with shape
                (batch, pool_size, item_emb_dim).
            history_item_indices: Long tensor of shape (batch, seq_len).

        Returns:
            Float tensor of target-attended history embeddings with shape
            (batch, pool_size, item_emb_dim).
        """
        history_emb = self.item_embedding(history_item_indices)
        valid_mask = history_item_indices != PAD_UNK_IDX
        has_history = valid_mask.any(dim=1, keepdim=True)
        # Keep all entries finite for cold-start rows so softmax never sees all -inf, then zero them out via valid_mask.
        softmax_mask = valid_mask | (~has_history)

        scale = math.sqrt(self.config.item_emb_dim)
        scores = torch.bmm(query_emb, history_emb.transpose(1, 2)) / scale
        attn_logits = scores.masked_fill(~softmax_mask.unsqueeze(1), float("-inf"))
        attn_weights = torch.softmax(attn_logits, dim=-1) * valid_mask.unsqueeze(1).to(history_emb.dtype)
        return torch.bmm(attn_weights, history_emb)

    def _score_from_input_vector(self, x0: torch.Tensor) -> torch.Tensor:
        """Pass concatenated feature vectors through parallel Cross and Deep branches.

        Args:
            x0: Concatenated feature tensor of shape (batch, input_dim).

        Returns:
            Float tensor of raw logits with shape (batch,).
        """
        x_cross = x0
        for cross_layer in self.cross_layers:
            x_cross = cross_layer(x0, x_cross)

        x_deep = self.deep_network(x0)
        combined = torch.cat([x_cross, x_deep], dim=-1)
        return self.output_head(combined).squeeze(-1)

    def score_candidate_pool(
        self,
        candidate_pools: torch.Tensor,
        history_item_indices: torch.Tensor,
        country_idx: torch.Tensor,
        month: torch.Tensor,
    ) -> torch.Tensor:
        """Score a pool of candidate items per example using shared history lookups.

        Args:
            candidate_pools: Long tensor of shape (batch, pool_size).
            history_item_indices: Long tensor of shape (batch, seq_len).
            country_idx: Long tensor of shape (batch,).
            month: Long tensor of shape (batch,).

        Returns:
            Float tensor of raw logits with shape (batch, pool_size).
        """
        batch_size, pool_size = candidate_pools.shape
        candidate_emb = self.item_embedding(candidate_pools)
        if self.config.history_aggregation == HISTORY_AGGREGATION_MEAN:
            pooled_history = self._pool_history_mean(history_item_indices).unsqueeze(1).expand(-1, pool_size, -1)
        else:
            pooled_history = self._pool_history_target_attention(candidate_emb, history_item_indices)
        country_emb = self.country_embedding(country_idx).unsqueeze(1).expand(-1, pool_size, -1)
        month_emb = self.month_embedding(month).unsqueeze(1).expand(-1, pool_size, -1)

        x0 = torch.cat([candidate_emb, pooled_history, country_emb, month_emb], dim=-1)
        return self._score_from_input_vector(x0.reshape(batch_size * pool_size, -1)).reshape(batch_size, pool_size)

    def forward(
        self,
        candidate_item_idx: torch.Tensor,
        history_item_indices: torch.Tensor,
        country_idx: torch.Tensor,
        month: torch.Tensor,
    ) -> torch.Tensor:
        """Compute raw binary classification logits for candidate examples.

        Args:
            candidate_item_idx: Long tensor of shape (batch,) with values
                in [0, num_items].
            history_item_indices: Long tensor of shape (batch, seq_len)
                padded with PAD_UNK_IDX (0).
            country_idx: Long tensor of shape (batch,) with values in
                [0, num_countries].
            month: Long tensor of shape (batch,) with values in [0, 12].

        Returns:
            Float tensor of raw logits with shape (batch,).
        """
        candidate_emb = self.item_embedding(candidate_item_idx)
        if self.config.history_aggregation == HISTORY_AGGREGATION_MEAN:
            pooled_history = self._pool_history_mean(history_item_indices)
        else:
            pooled_history = self._pool_history_target_attention(
                candidate_emb.unsqueeze(1), history_item_indices
            ).squeeze(1)
        country_emb = self.country_embedding(country_idx)
        month_emb = self.month_embedding(month)
        x0 = torch.cat([candidate_emb, pooled_history, country_emb, month_emb], dim=-1)
        return self._score_from_input_vector(x0)

    @torch.no_grad()
    def predict_proba(
        self,
        candidate_item_idx: torch.Tensor,
        history_item_indices: torch.Tensor,
        country_idx: torch.Tensor,
        month: torch.Tensor,
    ) -> torch.Tensor:
        """Compute predicted purchase probabilities in (0, 1) for inference.

        Runs ``forward`` in evaluation/no-grad mode and applies ``torch.sigmoid``.

        Args:
            candidate_item_idx: Long tensor of shape (batch,).
            history_item_indices: Long tensor of shape (batch, seq_len).
            country_idx: Long tensor of shape (batch,).
            month: Long tensor of shape (batch,).

        Returns:
            Float tensor of probabilities with shape (batch,).
        """
        was_training = self.training
        self.eval()
        try:
            logits = self.forward(candidate_item_idx, history_item_indices, country_idx, month)
            return torch.sigmoid(logits)
        finally:
            self.train(was_training)


def save_model_artifact(model: DCNRanker, artifact_path: str | Path) -> Path:
    """Persist a trained DCNRanker checkpoint (config + weights) to disk.

    Creates parent directories if needed and writes a single ".pt" dictionary
    containing "config" (serialized DCNConfig) and "state_dict".

    Args:
        model: Trained DCNRanker instance.
        artifact_path: Target file path (e.g., "models/dcn_model.pt").

    Returns:
        The resolved Path to the written checkpoint file.

    Raises:
        TypeError: If model is not a DCNRanker or artifact_path is not str/Path.
        ValueError: If artifact_path is empty or whitespace-only.
        IsADirectoryError: If artifact_path points to an existing directory.
    """
    if not isinstance(model, DCNRanker):
        raise TypeError(f"Expected a DCNRanker, got {type(model)}")
    if not isinstance(artifact_path, (str, Path)):
        raise TypeError(f"artifact_path must be a str or Path, got {type(artifact_path)}")
    if not str(artifact_path).strip():
        raise ValueError("artifact_path cannot be empty or whitespace")

    target_path = Path(artifact_path)
    if target_path.exists() and target_path.is_dir():
        raise IsADirectoryError(f"artifact_path points to an existing directory: {target_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, target_path)
    return target_path.resolve()


def load_model_artifact(artifact_path: str | Path) -> DCNRanker:
    """Load a persisted DCNRanker checkpoint on CPU in evaluation mode.

    Reconstructs DCNConfig and DCNRanker from the saved checkpoint and loads
    its weights with map_location="cpu" and weights_only=True for deterministic
    offline evaluation and online FastAPI serving.

    Args:
        artifact_path: Path to a ".pt" file created by ``save_model_artifact``.

    Returns:
        Loaded DCNRanker instance in ``eval()`` mode on CPU.

    Raises:
        TypeError: If artifact_path is neither a str nor a pathlib.Path.
        ValueError: If artifact_path is empty/whitespace or the checkpoint
            payload is malformed.
        FileNotFoundError: If artifact_path does not exist.
    """
    if not isinstance(artifact_path, (str, Path)):
        raise TypeError(f"artifact_path must be a str or Path, got {type(artifact_path)}")
    if not str(artifact_path).strip():
        raise ValueError("artifact_path cannot be empty or whitespace")

    source_path = Path(artifact_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {source_path}")

    checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "state_dict" not in checkpoint:
        raise ValueError(f'Invalid checkpoint format in {source_path}: expected "config" and "state_dict"')

    raw_config = checkpoint["config"]
    if not isinstance(raw_config, dict):
        raise ValueError(f"Invalid checkpoint config in {source_path}: expected a dict, got {type(raw_config)}")

    missing_fields = DCN_CONFIG_FIELD_NAMES - set(raw_config.keys())
    extra_fields = set(raw_config.keys()) - DCN_CONFIG_FIELD_NAMES
    if missing_fields or extra_fields:
        raise ValueError(
            f"Invalid checkpoint config fields in {source_path}: missing={missing_fields}, unexpected={extra_fields}"
        )

    raw_hidden_dims = raw_config["mlp_hidden_dims"]
    if isinstance(raw_hidden_dims, (str, bytes)) or not isinstance(raw_hidden_dims, Sequence):
        raise ValueError(
            f'Invalid checkpoint "mlp_hidden_dims" in {source_path}: expected a sequence, got {type(raw_hidden_dims)}'
        )

    state_dict = checkpoint["state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError(f'Invalid checkpoint "state_dict" in {source_path}: expected a dict, got {type(state_dict)}')

    config_dict = dict(raw_config)
    config_dict["mlp_hidden_dims"] = tuple(raw_hidden_dims)
    config = DCNConfig(**config_dict)

    model = DCNRanker(config)
    model.load_state_dict(state_dict)
    model.eval()
    return model
