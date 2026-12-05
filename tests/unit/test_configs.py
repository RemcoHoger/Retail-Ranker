"""Unit tests for centralized configuration dataclasses in ``configs/configs.py``.

Verifies stdlib-only imports (so the slim serving Docker image stays isolated),
frozen immutability, default values, and single-source-of-truth alias parity
across ``models``, ``features``, ``training``, ``evaluation``, and scripts.
"""

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import pytest

from configs.configs import (
    EvaluationConfig,
    FeatureConfig,
    ModelConfig,
    PathsConfig,
    TrainingConfig,
    run_config,
)
from retail_ranker.evaluation import (
    DEFAULT_EVAL_K,
    DEFAULT_NUM_EVAL_NEGATIVES,
    EVAL_BCE_BATCH_SIZE,
    EVAL_CHUNK_SIZE,
)
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    DEFAULT_MAX_HISTORY_LEN,
    DEFAULT_NUM_NEGATIVES,
    DEFAULT_TRAIN_FRACTION,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from retail_ranker.models import (
    DEFAULT_COUNTRY_EMB_DIM,
    DEFAULT_DROPOUT,
    DEFAULT_HISTORY_AGGREGATION,
    DEFAULT_ITEM_EMB_DIM,
    DEFAULT_MLP_HIDDEN_DIMS,
    DEFAULT_MONTH_EMB_DIM,
    DEFAULT_NUM_CROSS_LAYERS,
    MODEL_ARTIFACT_FILENAME,
)
from retail_ranker.training import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONTEXT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MLFLOW_EXPERIMENT,
    DEFAULT_WEIGHT_DECAY,
    METRICS_ARTIFACT_FILENAME,
)
from scripts.generate_synthetic_models import DEFAULT_SEED

CONFIGS_PATH = Path(__file__).resolve().parents[2] / "configs" / "configs.py"


def test_configs_module_imports_only_stdlib_modules() -> None:
    tree = ast.parse(CONFIGS_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])

    non_stdlib = imported_roots - sys.stdlib_module_names
    assert not non_stdlib, f"configs/configs.py must stay stdlib-only, found: {sorted(non_stdlib)}"


def test_centralized_configs_match_module_aliases_and_are_immutable() -> None:
    assert PathsConfig.model_artifact_filename == MODEL_ARTIFACT_FILENAME == "dcn_model.pt"
    assert PathsConfig.popularity_artifact_filename == POPULARITY_ARTIFACT_FILENAME == "popularity.parquet"
    assert PathsConfig.mappings_artifact_filename == MAPPINGS_ARTIFACT_FILENAME == "mappings.json"
    assert (
        PathsConfig.customer_histories_artifact_filename
        == CUSTOMER_HISTORIES_ARTIFACT_FILENAME
        == "customer_histories.parquet"
    )
    assert PathsConfig.metrics_artifact_filename == METRICS_ARTIFACT_FILENAME == "metrics.json"

    assert ModelConfig.item_emb_dim == DEFAULT_ITEM_EMB_DIM == 32
    assert ModelConfig.country_emb_dim == DEFAULT_COUNTRY_EMB_DIM == 8
    assert ModelConfig.month_emb_dim == DEFAULT_MONTH_EMB_DIM == 4
    assert ModelConfig.num_cross_layers == DEFAULT_NUM_CROSS_LAYERS == 2
    assert ModelConfig.mlp_hidden_dims == DEFAULT_MLP_HIDDEN_DIMS == (64, 32)
    assert ModelConfig.dropout == DEFAULT_DROPOUT == 0.2
    assert ModelConfig.history_aggregation == DEFAULT_HISTORY_AGGREGATION == "target_attention"

    assert FeatureConfig.train_fraction == DEFAULT_TRAIN_FRACTION == 0.8
    assert FeatureConfig.max_history_len == DEFAULT_MAX_HISTORY_LEN == 50
    assert FeatureConfig.num_negatives == DEFAULT_NUM_NEGATIVES == 4

    assert TrainingConfig.epochs == DEFAULT_EPOCHS == 5
    assert TrainingConfig.batch_size == DEFAULT_BATCH_SIZE == 1024
    assert TrainingConfig.learning_rate == DEFAULT_LEARNING_RATE == 1e-3
    assert TrainingConfig.weight_decay == DEFAULT_WEIGHT_DECAY == 1e-4
    assert TrainingConfig.context_dropout == DEFAULT_CONTEXT_DROPOUT == 0.1
    assert TrainingConfig.mlflow_experiment == DEFAULT_MLFLOW_EXPERIMENT == "retail-ranker"

    assert EvaluationConfig.eval_k == DEFAULT_EVAL_K == 10
    assert EvaluationConfig.num_eval_negatives == DEFAULT_NUM_EVAL_NEGATIVES == 99
    assert EvaluationConfig.eval_chunk_size == EVAL_CHUNK_SIZE == 512
    assert EvaluationConfig.eval_bce_batch_size == EVAL_BCE_BATCH_SIZE == 8192

    assert run_config.default_random_seed == DEFAULT_SEED == 42
    with pytest.raises(FrozenInstanceError):
        run_config.default_random_seed = 99  # type: ignore[misc]
