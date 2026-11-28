"""Configuration dataclasses for data paths, training runs, and API serving."""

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
    raw_data_path: str = "data/raw/data.xlsx"
    processed_data_path: str = "data/processed"
    processed_parquet_path: str = "data/processed/data.parquet"
    models_dir: str = "models"


@dataclass(frozen=True)
class _RunConfig:
    """
    This class should not be used directly without instantiation. Always use the run_config in this module.
    """

    default_random_seed: int = 42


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


@dataclass(
    init=False,
)
class ModelConfig:
    pass


run_config = _RunConfig()
