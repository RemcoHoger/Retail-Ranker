"""Centralized stdlib-only configuration dataclasses for paths, features, training, evaluation, and API serving.

Kept strictly free of third-party imports so the slim serving Docker image
(``infra/build/Dockerfile``) can import ``configs.configs`` without pulling
training or orchestration dependencies.
"""

from dataclasses import dataclass
import os


def _parse_positive_int_env(env_name: str, default: int | None = None) -> int | None:
    """Parse an optional positive integer environment variable.

    Args:
        env_name: Environment variable name to read.
        default: Fallback value when the variable is unset.

    Returns:
        Parsed strictly positive integer, or ``default`` when unset.

    Raises:
        ValueError: If the variable is set to a non-integer or integer ``< 1``.
    """
    raw_value = os.environ.get(env_name)
    if raw_value is None:
        return default
    stripped = raw_value.strip()
    if not stripped:
        raise ValueError(f"Environment variable {env_name} must be a positive integer, got {raw_value!r}")
    try:
        parsed = int(stripped)
    except ValueError as exc:
        raise ValueError(f"Environment variable {env_name} must be a positive integer, got {raw_value!r}") from exc
    if parsed < 1:
        raise ValueError(f"Environment variable {env_name} must be >= 1, got {parsed}")
    return parsed


@dataclass(init=False, frozen=True)
class PathsConfig:
    """Filesystem paths and serving artifact filenames shared by offline and online stages."""

    raw_data_path: str = "data/raw/data.xlsx"
    processed_data_path: str = "data/processed"
    processed_parquet_path: str = "data/processed/data.parquet"
    models_dir: str = "models"
    model_artifact_filename: str = "dcn_model.pt"
    popularity_artifact_filename: str = "popularity.parquet"
    mappings_artifact_filename: str = "mappings.json"
    customer_histories_artifact_filename: str = "customer_histories.parquet"
    metrics_artifact_filename: str = "metrics.json"
    promotion_artifact_filename: str = "promotion.json"


@dataclass(frozen=True)
class _RunConfig:
    """Global run-level constants. Use the module-level ``run_config`` instance."""

    default_random_seed: int = 42


@dataclass(init=False, frozen=True)
class ModelConfig:
    """Default architectural hyperparameters for ``DCNRanker``."""

    item_emb_dim: int = 32
    country_emb_dim: int = 8
    month_emb_dim: int = 4
    num_cross_layers: int = 2
    mlp_hidden_dims: tuple[int, ...] = (64, 32)
    dropout: float = 0.2
    history_aggregation: str = "target_attention"


@dataclass(init=False, frozen=True)
class FeatureConfig:
    """Default feature-engineering parameters for temporal splitting and history encoding."""

    train_fraction: float = 0.8
    max_history_len: int = 50
    num_negatives: int = 4


@dataclass(init=False, frozen=True)
class TrainingConfig:
    """Default optimization and experiment-tracking settings for CPU training."""

    epochs: int = 5
    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    context_dropout: float = 0.1
    mlflow_experiment: str = "retail-ranker"


@dataclass(init=False, frozen=True)
class EvaluationConfig:
    """Default offline ranking benchmark settings."""

    eval_k: int = 10
    num_eval_negatives: int = 99
    eval_chunk_size: int = 512
    eval_bce_batch_size: int = 8192
    min_ndcg_lift: float = 0.0


@dataclass(frozen=True)
class APIConfig:
    """Configuration for the online FastAPI candidate-ranking service.

    Attributes:
        artifacts_dir: Directory containing persisted serving artifacts
            (``dcn_model.pt``, ``mappings.json``, ``popularity.parquet``, and
            ``customer_histories.parquet``).
        max_candidates: Maximum number of candidate stock codes allowed per
            ``POST /v1/rank`` request.
        torch_num_threads: Optional CPU thread cap passed to
            ``torch.set_num_threads`` during application startup.
    """

    artifacts_dir: str = PathsConfig.models_dir
    max_candidates: int = 500
    torch_num_threads: int | None = None

    @classmethod
    def from_env(cls) -> "APIConfig":
        """Build an ``APIConfig`` instance from environment variables.

        Reads ``MODELS_DIR``, ``MAX_CANDIDATES``, and ``TORCH_NUM_THREADS``.

        Returns:
            Populated ``APIConfig`` instance.

        Raises:
            ValueError: If ``MODELS_DIR`` is blank/whitespace or numeric env
                vars are invalid or ``< 1``.
        """
        raw_models_dir = os.environ.get("MODELS_DIR")
        if raw_models_dir is None:
            artifacts_dir = PathsConfig.models_dir
        else:
            artifacts_dir = raw_models_dir.strip()
            if not artifacts_dir:
                raise ValueError("Environment variable MODELS_DIR cannot be empty or whitespace")

        max_candidates = _parse_positive_int_env("MAX_CANDIDATES", default=500)
        assert max_candidates is not None
        torch_num_threads = _parse_positive_int_env("TORCH_NUM_THREADS", default=None)
        return cls(
            artifacts_dir=artifacts_dir,
            max_candidates=max_candidates,
            torch_num_threads=torch_num_threads,
        )


run_config = _RunConfig()
