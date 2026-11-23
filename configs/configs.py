from dataclasses import dataclass, field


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


@dataclass(
    init=False,
)
class ModelConfig:
    pass


run_config = _RunConfig()
