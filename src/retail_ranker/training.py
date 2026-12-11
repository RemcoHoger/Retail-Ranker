"""CPU training, artifact persistence, and MLflow experiment tracking pipeline.

This module orchestrates the offline model training workflow:
 * Build CPU PyTorch DataLoaders from Polars ranking datasets with vectorized
   history padding and deterministic batch shuffling.
 * Train ``DCNRanker`` with Binary Cross-Entropy (BCEWithLogitsLoss) and AdamW.
 * Benchmark ``DCNRanker`` against ``PopularityRanker`` via
   ``retail_ranker.evaluation.evaluate_ranking_models``.
 * Persist the full serving bundle (``dcn_model.pt``, ``metrics.json``,
   ``popularity.parquet``, ``mappings.json``, and
   ``customer_histories.parquet``) to ``models/`` (``PathsConfig.models_dir``).
 * Log hyperparameters, per-epoch training loss, benchmark metrics, model tags,
   and all persisted artifacts to MLflow for reproducible experiment tracking.

Dependencies:
 * mlflow (local or remote experiment tracking)
 * numpy, polars, torch (batched CPU training)
 * configs.configs (PathsConfig, run_config)
 * retail_ranker.features (feature pipeline and serving artifact constants)
 * retail_ranker.models (DCNConfig, DCNRanker, PopularityRanker, checkpoint I/O)
 * retail_ranker.evaluation (offline HitRate@K / NDCG@K / BCE benchmarking)
 * retail_ranker.validation (shared input validation helpers)

Design choices:
 * ``main()`` defaults ``artifacts_dir`` to ``PathsConfig.models_dir``
   ("models") so running the training pipeline writes a ready-to-serve bundle
   locally and attaches every serving artifact to the MLflow run. Callers can
   still pass ``artifacts_dir=None`` for pure in-memory runs.
 * ``build_dataloader`` uses ``BatchSampler`` with ``batch_size=None`` so
   ``TensorDataset`` slices whole mini-batches in one vectorized op instead of
   collating millions of individual Python tuples.
 * Training applies independent contextual feature dropout (``context_dropout``)
   to ``country_idx`` and ``month`` by masking entries to ``PAD_UNK_IDX`` (0)
   so the ranker trains on missing/unseen context vectors and serves missing
   ``country`` or ``month`` inputs in-distribution. Offline ``country`` is
   already optional in ``retail_ranker.data.REQUIRED_COLUMNS``, while
   ``invoice_date`` remains required offline for chronological splitting and
   leakage-free history construction.
"""

from collections.abc import Callable, Sequence
from dataclasses import asdict
import json
import logging
from pathlib import Path
import time
from typing import Any

import mlflow
import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler, TensorDataset

from configs.configs import PathsConfig, TrainingConfig, run_config
from retail_ranker.evaluation import (
    DEFAULT_EVAL_K,
    DEFAULT_MIN_NDCG_LIFT,
    DEFAULT_NUM_EVAL_NEGATIVES,
    PromotionDecision,
    evaluate_promotion_gate,
    evaluate_ranking_models,
)
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    DEFAULT_MAX_HISTORY_LEN,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
    _save_serving_artifacts,
    main as run_feature_pipeline,
)
from retail_ranker.models import (
    DEFAULT_HISTORY_AGGREGATION,
    MODEL_ARTIFACT_FILENAME,
    VALID_HISTORY_AGGREGATIONS,
    DCNConfig,
    DCNRanker,
    PopularityRanker,
    pad_histories_to_tensor,
    save_model_artifact,
    series_to_tensor,
    validate_dcn_config,
    validate_tensor_index_bounds,
)
from retail_ranker.validation import (
    PAD_UNK_IDX,
    validate_artifacts_dir,
    validate_int,
    validate_mappings_dict,
    validate_positive_int,
    validate_ranking_dataframe,
    validate_real_number,
)

DEFAULT_EPOCHS = TrainingConfig.epochs
DEFAULT_BATCH_SIZE = TrainingConfig.batch_size
DEFAULT_LEARNING_RATE = TrainingConfig.learning_rate
DEFAULT_WEIGHT_DECAY = TrainingConfig.weight_decay
DEFAULT_CONTEXT_DROPOUT = TrainingConfig.context_dropout
DEFAULT_RANDOM_SEED = run_config.default_random_seed
DEFAULT_ARTIFACTS_DIR = PathsConfig.models_dir

METRICS_ARTIFACT_FILENAME = PathsConfig.metrics_artifact_filename
PROMOTION_ARTIFACT_FILENAME = PathsConfig.promotion_artifact_filename
DEFAULT_MLFLOW_EXPERIMENT = TrainingConfig.mlflow_experiment
FEATURE_OUTPUT_REQUIRED_KEYS = frozenset({"train_ranking", "test_ranking", "popularity", "mappings"})

PARENT_RUN_NAME = "retail-ranker-pipeline"
SHARED_EVAL_PARAM_KEYS = frozenset({"eval_k", "num_eval_negatives", "max_history_len", "seed"})
MODEL_RUN_METADATA: dict[str, tuple[str, str]] = {
    "popularity": ("popularity-baseline", "PopularityRanker"),
    "dcn": ("dcn-ranker", "DCNRanker"),
}
MODEL_SPECIFIC_ARTIFACTS: dict[str, frozenset[str]] = {
    "popularity": frozenset({POPULARITY_ARTIFACT_FILENAME}),
    "dcn": frozenset({MODEL_ARTIFACT_FILENAME}),
}

logger = logging.getLogger(__name__)


def build_dataloader(
    ranking_df: pl.DataFrame,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shuffle: bool = True,
    max_history_len: int = DEFAULT_MAX_HISTORY_LEN,
    seed: int = DEFAULT_RANDOM_SEED,
) -> DataLoader:
    """Convert a Polars ranking DataFrame into a CPU PyTorch DataLoader.

    Extracts "candidate_item_idx", "history_item_indices", "country_idx",
    "month", and "label" from ranking_df, right-pads (or truncates)
    variable-length "history_item_indices" lists to max_history_len using
    PAD_UNK_IDX (0), and wraps the resulting tensors in a TensorDataset-backed
    DataLoader with deterministic shuffling when shuffle=True.

    Args:
        ranking_df: Polars DataFrame matching RANKING_DATASET_SCHEMA from
            retail_ranker.features.
        batch_size: Number of examples per mini-batch. Must be >= 1.
        shuffle: Whether to shuffle examples each epoch.
        max_history_len: Fixed padded sequence length for purchase histories.
        seed: Random seed for reproducible DataLoader shuffling.

    Returns:
        A PyTorch DataLoader yielding tuples of
        (candidate_item_idx, history_item_indices, country_idx, month, label).

    Raises:
        TypeError: If ranking_df is not a polars.DataFrame or parameters have
            invalid types.
        ValueError: If ranking_df is empty, missing required columns, contains
            invalid indices/labels, or batch_size / max_history_len < 1.
    """
    validate_ranking_dataframe(ranking_df, "dataloader construction")
    validate_positive_int(batch_size, "batch_size")
    validate_positive_int(max_history_len, "max_history_len")
    validate_int(seed, "seed")
    if not isinstance(shuffle, bool):
        raise TypeError(f"shuffle must be a bool, got {type(shuffle)}")

    candidate_tensor = series_to_tensor(ranking_df["candidate_item_idx"], np.dtype(np.int64), torch.long)
    history_tensor = pad_histories_to_tensor(ranking_df, max_history_len)
    country_tensor = series_to_tensor(ranking_df["country_idx"], np.dtype(np.int64), torch.long)
    month_tensor = series_to_tensor(ranking_df["month"], np.dtype(np.int64), torch.long)
    label_tensor = series_to_tensor(ranking_df["label"], np.dtype(np.float32), torch.float32)

    dataset = TensorDataset(candidate_tensor, history_tensor, country_tensor, month_tensor, label_tensor)
    if shuffle:
        generator = torch.Generator().manual_seed(seed)
        base_sampler = RandomSampler(dataset, generator=generator)
    else:
        base_sampler = SequentialSampler(dataset)

    # BatchSampler lets TensorDataset slice whole batches in one vectorized op instead of row-by-row collation.
    batch_sampler = BatchSampler(base_sampler, batch_size=batch_size, drop_last=False)
    return DataLoader(dataset, sampler=batch_sampler, batch_size=None)


def _validate_context_dropout(context_dropout: float) -> None:
    """Ensure context_dropout is a finite real number in [0.0, 1.0).

    Args:
        context_dropout: Probability of masking each contextual feature
            (``country_idx`` or ``month``) to ``PAD_UNK_IDX`` during training.

    Raises:
        TypeError: If context_dropout is a bool or not an int/float.
        ValueError: If context_dropout is NaN/infinite or outside [0.0, 1.0).
    """
    validate_real_number(context_dropout, "context_dropout")
    if not (0.0 <= context_dropout < 1.0):
        raise ValueError(f"context_dropout must be in [0.0, 1.0), got {context_dropout}")


def _apply_context_dropout(
    country_idx: torch.Tensor,
    month: torch.Tensor,
    context_dropout: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independently mask ``country_idx`` and ``month`` tokens to ``PAD_UNK_IDX``.

    Returns new masked tensors without mutating the source batch slices so
    shared ``TensorDataset`` storage remains intact across epochs.

    Args:
        country_idx: Long tensor of shape (batch,).
        month: Long tensor of shape (batch,).
        context_dropout: Independent drop probability in [0.0, 1.0).
        generator: Seeded PyTorch RNG generator for reproducible masking.

    Returns:
        Tuple of (masked_country_idx, masked_month) tensors.
    """
    if context_dropout == 0.0:
        return country_idx, month

    country_mask = torch.rand(country_idx.shape, generator=generator, device=country_idx.device) < context_dropout
    month_mask = torch.rand(month.shape, generator=generator, device=month.device) < context_dropout
    return (
        country_idx.masked_fill(country_mask, PAD_UNK_IDX),
        month.masked_fill(month_mask, PAD_UNK_IDX),
    )


def train_dcn_model(
    train_ranking_df: pl.DataFrame,
    config: DCNConfig,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    context_dropout: float = DEFAULT_CONTEXT_DROPOUT,
    max_history_len: int = DEFAULT_MAX_HISTORY_LEN,
    seed: int = DEFAULT_RANDOM_SEED,
    on_epoch_end: Callable[[int, float], None] | None = None,
) -> tuple[DCNRanker, dict[str, list[float]]]:
    """Train a DCNRanker on CPU using Binary Cross-Entropy loss.

    Seeds PyTorch deterministically, optimizes DCNRanker with
    nn.BCEWithLogitsLoss and torch.optim.AdamW (L2 regularization via
    weight_decay), applies independent training-time context dropout to
    ``country_idx`` and ``month``, and records the mean training BCE loss per
    epoch.

    Args:
        train_ranking_df: Training ranking DataFrame from retail_ranker.features.
        config: DCNConfig defining the model architecture.
        epochs: Number of full passes over train_ranking_df. Must be >= 1.
        batch_size: Mini-batch size for training.
        learning_rate: AdamW learning rate.
        weight_decay: AdamW L2 regularization coefficient.
        context_dropout: Independent probability in [0.0, 1.0) of replacing
            ``country_idx`` or ``month`` entries with ``PAD_UNK_IDX`` (0) in
            each training mini-batch.
        max_history_len: Fixed sequence length for history padding.
        seed: Random seed for weight initialization, batch shuffling, and
            context dropout masking.
        on_epoch_end: Optional callback invoked as ``on_epoch_end(epoch, loss)``
            after each 1-indexed epoch (e.g., for live MLflow metric logging).

    Returns:
        A tuple (trained_model, training_history) where trained_model is set to
        ``eval()`` mode on CPU and training_history contains
        {"train_loss": [...]}.

    Raises:
        TypeError: If any argument has an invalid type.
        ValueError: If epochs < 1, hyperparameters are out of range, or
            training inputs fail schema/bounds validation.
    """
    validate_dcn_config(config)
    validate_positive_int(epochs, "epochs")
    validate_real_number(learning_rate, "learning_rate")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be > 0.0, got {learning_rate}")
    validate_real_number(weight_decay, "weight_decay")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0.0, got {weight_decay}")
    _validate_context_dropout(context_dropout)
    validate_int(seed, "seed")
    if on_epoch_end is not None and not callable(on_epoch_end):
        raise TypeError(f"on_epoch_end must be callable or None, got {type(on_epoch_end)}")

    train_loader = build_dataloader(
        train_ranking_df,
        batch_size=batch_size,
        shuffle=True,
        max_history_len=max_history_len,
        seed=seed,
    )
    candidate_tensor, history_tensor, country_tensor, _, _ = train_loader.dataset.tensors
    validate_tensor_index_bounds(candidate_tensor, history_tensor, country_tensor, config, "DCN training")

    torch.manual_seed(seed)
    dropout_generator = torch.Generator().manual_seed(seed)
    model = DCNRanker(config)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    logger.info(
        "Starting DCN training: %d rows, %d epochs, batch_size=%d, lr=%g, context_dropout=%g",
        len(train_ranking_df),
        epochs,
        batch_size,
        learning_rate,
        context_dropout,
    )
    train_losses: list[float] = []
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        epoch_loss_sum = 0.0
        total_examples = 0

        for candidate_idx, history_idx, country_idx, month, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch_country_idx, batch_month = _apply_context_dropout(
                country_idx,
                month,
                context_dropout,
                dropout_generator,
            )
            logits = model(candidate_idx, history_idx, batch_country_idx, batch_month)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_examples = labels.size(0)
            epoch_loss_sum += loss.item() * batch_examples
            total_examples += batch_examples

        epoch_loss = epoch_loss_sum / total_examples
        train_losses.append(epoch_loss)
        logger.info(
            "Epoch %d/%d - train_loss: %.6f (%.2fs)",
            epoch,
            epochs,
            epoch_loss,
            time.perf_counter() - epoch_start,
        )
        if on_epoch_end is not None:
            on_epoch_end(epoch, epoch_loss)

    model.eval()
    return model, {"train_loss": train_losses}


def _serialize_mlflow_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert container-typed parameter values to strings for MLflow logging.

    Args:
        params: Mapping of parameter names to values.

    Returns:
        Dictionary suitable for ``mlflow.log_params``.
    """
    return {key: str(value) if isinstance(value, (tuple, list, dict)) else value for key, value in params.items()}


def _validate_mlflow_inputs(
    config: DCNConfig,
    training_params: dict[str, Any],
    training_history: dict[str, list[float]],
    metrics: dict[str, dict[str, float]],
    experiment_name: str,
    tracking_uri: str | Path | None,
    artifact_paths: Sequence[str | Path],
) -> tuple[list[float], dict[str, dict[str, float]]]:
    """Validate all inputs to ``log_experiment_to_mlflow`` before starting a run.

    Args:
        config: DCNConfig used for training.
        training_params: Training hyperparameters dictionary.
        training_history: Dict containing "train_loss" per epoch.
        metrics: Nested per-model benchmark metrics dictionary.
        experiment_name: Target MLflow experiment name.
        tracking_uri: Optional MLflow tracking URI.
        artifact_paths: Sequence of local artifact file paths.

    Returns:
        Tuple of (validated_losses, validated_metrics) with finite float values.

    Raises:
        TypeError: If any input has an invalid type.
        ValueError: If strings are empty or numeric values are non-finite.
    """
    validate_dcn_config(config)
    if not isinstance(training_params, dict):
        raise TypeError(f"training_params must be a dict, got {type(training_params)}")
    if not isinstance(training_history, dict):
        raise TypeError(f"training_history must be a dict, got {type(training_history)}")
    if not isinstance(metrics, dict):
        raise TypeError(f"metrics must be a dict, got {type(metrics)}")
    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ValueError("experiment_name must be a non-empty string")
    if tracking_uri is not None:
        if not isinstance(tracking_uri, (str, Path)):
            raise TypeError(f"tracking_uri must be a str, Path, or None, got {type(tracking_uri)}")
        if not str(tracking_uri).strip():
            raise ValueError("tracking_uri cannot be empty or whitespace")
    if isinstance(artifact_paths, (str, bytes, Path)) or not isinstance(artifact_paths, Sequence):
        raise TypeError(f"artifact_paths must be a sequence of file paths, got {type(artifact_paths)}")

    validated_losses: list[float] = []
    for loss_value in training_history.get("train_loss", ()):
        validate_real_number(loss_value, "train_loss")
        validated_losses.append(float(loss_value))

    validated_metrics: dict[str, dict[str, float]] = {}
    for model_name, model_metrics in metrics.items():
        if not isinstance(model_metrics, dict):
            raise TypeError(f'metrics["{model_name}"] must be a dict, got {type(model_metrics)}')
        validated_metrics[model_name] = {}
        for metric_name, metric_value in model_metrics.items():
            validate_real_number(metric_value, f"{model_name}_{metric_name}")
            validated_metrics[model_name][metric_name] = float(metric_value)

    return validated_losses, validated_metrics


def _compute_parent_lift_metrics(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    """Compute DCN-over-Popularity lift summary metrics for the parent MLflow run.

    Args:
        metrics: Validated per-model metrics dictionary.

    Returns:
        Dictionary of lift metrics (empty if either model or metric is absent).
    """
    dcn_metrics = metrics.get("dcn", {})
    pop_metrics = metrics.get("popularity", {})
    lift_metrics: dict[str, float] = {}
    if "hit_rate_at_k" in dcn_metrics and "hit_rate_at_k" in pop_metrics:
        lift_metrics["hit_rate_lift_at_k"] = dcn_metrics["hit_rate_at_k"] - pop_metrics["hit_rate_at_k"]
    if "ndcg_at_k" in dcn_metrics and "ndcg_at_k" in pop_metrics:
        lift_metrics["ndcg_lift_at_k"] = dcn_metrics["ndcg_at_k"] - pop_metrics["ndcg_at_k"]
    return lift_metrics


def _partition_artifacts_by_run(artifact_paths: Sequence[str | Path]) -> tuple[list[Path], dict[str, list[Path]]]:
    """Split existing artifact paths into shared parent files and per-model files.

    Args:
        artifact_paths: Sequence of local file paths.

    Returns:
        Tuple of (shared_artifacts, model_artifacts_by_name).
    """
    existing_artifacts = [Path(p) for p in artifact_paths if Path(p).is_file()]
    all_model_artifact_names = frozenset().union(*MODEL_SPECIFIC_ARTIFACTS.values())
    shared_artifacts = [p for p in existing_artifacts if p.name not in all_model_artifact_names]
    model_artifacts = {
        model_name: [p for p in existing_artifacts if p.name in filenames]
        for model_name, filenames in MODEL_SPECIFIC_ARTIFACTS.items()
    }
    return shared_artifacts, model_artifacts


def _build_promotion_tags(promotion: PromotionDecision) -> dict[str, str]:
    """Build MLflow run tags describing the offline promotion-gate decision."""
    return {
        "champion_model": promotion.champion_model,
        "dcn_promoted": str(promotion.dcn_promoted).lower(),
        "quality_gate": "passed" if promotion.dcn_promoted else "demoted",
    }


def log_experiment_to_mlflow(
    config: DCNConfig,
    training_params: dict[str, Any],
    training_history: dict[str, list[float]],
    metrics: dict[str, dict[str, float]],
    experiment_name: str = DEFAULT_MLFLOW_EXPERIMENT,
    tracking_uri: str | Path | None = None,
    artifact_paths: Sequence[str | Path] = (),
    promotion: PromotionDecision | None = None,
) -> str:
    """Log pipeline, Popularity Baseline, and DCN runs as nested MLflow runs.

    Starts a parent pipeline run (with lift summary metrics and shared
    serving/summary artifacts) and logs one nested child run per model in
    ``metrics`` (e.g., ``popularity-baseline`` and ``dcn-ranker``) using shared
    metric names (``hit_rate_at_k``, ``ndcg_at_k``) so MLflow automatically
    plots both models on the same comparison charts.

    Args:
        config: DCNConfig used for training.
        training_params: Training hyperparameters (epochs, batch_size, lr, etc.).
        training_history: Dict containing "train_loss" per epoch for the DCN.
        metrics: Nested benchmark metrics from ``evaluate_ranking_models``.
        experiment_name: MLflow experiment name.
        tracking_uri: Optional MLflow tracking URI (e.g., local directory,
            SQLite URI, or HTTP tracking server). Uses MLflow's default local
            store (``./mlruns``) when None.
        artifact_paths: Optional sequence of local artifact files to attach.

    Returns:
        The created parent MLflow run_id string.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If experiment_name/tracking_uri is empty or metrics/losses
            contain non-finite values.
    """
    validated_losses, validated_metrics = _validate_mlflow_inputs(
        config,
        training_params,
        training_history,
        metrics,
        experiment_name,
        tracking_uri,
        artifact_paths,
    )

    shared_artifacts, model_artifacts_by_name = _partition_artifacts_by_run(artifact_paths)
    shared_params = _serialize_mlflow_params(
        {key: value for key, value in training_params.items() if key in SHARED_EVAL_PARAM_KEYS}
    )
    dcn_params = _serialize_mlflow_params({**asdict(config), **training_params})
    parent_lift_metrics = _compute_parent_lift_metrics(validated_metrics)

    if tracking_uri is not None:
        mlflow.set_tracking_uri(str(tracking_uri))
    mlflow.set_experiment(experiment_name)

    parent_tags = {"run_role": "pipeline"}
    if promotion is not None:
        parent_tags.update(_build_promotion_tags(promotion))

    with mlflow.start_run(run_name=PARENT_RUN_NAME) as parent_run:
        mlflow.set_tags(parent_tags)
        if shared_params:
            mlflow.log_params(shared_params)
        if parent_lift_metrics:
            mlflow.log_metrics(parent_lift_metrics)
        for path in shared_artifacts:
            mlflow.log_artifact(str(path))

        for model_name, model_metrics in validated_metrics.items():
            run_name, model_type = MODEL_RUN_METADATA.get(model_name, (model_name, model_name))
            model_artifacts = model_artifacts_by_name.get(model_name, [])

            with mlflow.start_run(run_name=run_name, nested=True):
                mlflow.set_tags({"run_role": "model", "model_type": model_type})
                if model_name == "dcn":
                    mlflow.log_params(dcn_params)
                    for epoch, loss_value in enumerate(validated_losses, start=1):
                        mlflow.log_metric("train_loss", loss_value, step=epoch)
                elif shared_params:
                    mlflow.log_params(shared_params)

                if model_metrics:
                    mlflow.log_metrics(model_metrics)
                for path in model_artifacts:
                    mlflow.log_artifact(str(path))

        return parent_run.info.run_id


def _persist_run_artifacts(
    artifacts_dir: Path,
    model: DCNRanker,
    metrics: dict[str, dict[str, float]],
    feature_outputs: dict[str, Any],
    features_already_persisted: bool,
    promotion: PromotionDecision | None = None,
) -> list[Path]:
    """Save model checkpoint, metrics, and serving feature artifacts to disk.

    Args:
        artifacts_dir: Validated destination directory.
        model: Trained DCNRanker instance.
        metrics: Offline benchmark metrics dictionary.
        feature_outputs: Feature pipeline output dictionary.
        features_already_persisted: Whether ``run_feature_pipeline`` already
            wrote the feature artifacts into artifacts_dir.

    Returns:
        Ordered list of resolved Paths to every persisted artifact file.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if not features_already_persisted:
        if "customer_histories" in feature_outputs:
            _save_serving_artifacts(
                artifacts_dir,
                feature_outputs["popularity"],
                feature_outputs["mappings"],
                feature_outputs["customer_histories"],
            )
        else:
            feature_outputs["popularity"].write_parquet(artifacts_dir / POPULARITY_ARTIFACT_FILENAME)
            (artifacts_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(
                json.dumps(feature_outputs["mappings"], indent=2, sort_keys=True),
                encoding="utf-8",
            )

    model_path = save_model_artifact(model, artifacts_dir / MODEL_ARTIFACT_FILENAME)
    metrics_path = (artifacts_dir / METRICS_ARTIFACT_FILENAME).resolve()
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

    artifact_paths: list[Path] = [model_path, metrics_path]
    if promotion is not None:
        promotion_path = (artifacts_dir / PROMOTION_ARTIFACT_FILENAME).resolve()
        promotion_path.write_text(json.dumps(asdict(promotion), indent=2, sort_keys=True), encoding="utf-8")
        artifact_paths.append(promotion_path)
    for filename in (
        POPULARITY_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    ):
        candidate = (artifacts_dir / filename).resolve()
        if candidate.is_file():
            artifact_paths.append(candidate)
    return artifact_paths


def main(
    feature_outputs: dict[str, Any] | None = None,
    artifacts_dir: str | Path | None = DEFAULT_ARTIFACTS_DIR,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    context_dropout: float = DEFAULT_CONTEXT_DROPOUT,
    max_history_len: int = DEFAULT_MAX_HISTORY_LEN,
    history_aggregation: str = DEFAULT_HISTORY_AGGREGATION,
    eval_k: int = DEFAULT_EVAL_K,
    num_eval_negatives: int = DEFAULT_NUM_EVAL_NEGATIVES,
    min_ndcg_lift: float = DEFAULT_MIN_NDCG_LIFT,
    seed: int = DEFAULT_RANDOM_SEED,
    enable_mlflow: bool = True,
    mlflow_experiment_name: str = DEFAULT_MLFLOW_EXPERIMENT,
    mlflow_tracking_uri: str | Path | None = None,
) -> dict[str, Any]:
    """Run the end-to-end training, evaluation, artifact saving, and MLflow pipeline.

    Obtains feature datasets and serving artifacts (calling
    ``retail_ranker.features.main`` when feature_outputs is None), initializes
    PopularityRanker and DCNConfig, trains DCNRanker, benchmarks both models on
    the test split, persists all serving and model artifacts to artifacts_dir
    (defaulting to ``PathsConfig.models_dir`` = ``"models"``), and logs params,
    curves, metrics, and artifacts to MLflow.

    Args:
        feature_outputs: Optional output dictionary from
            ``retail_ranker.features.main``.
        artifacts_dir: Directory where ``dcn_model.pt``, ``metrics.json``,
            ``popularity.parquet``, ``mappings.json``, and
            ``customer_histories.parquet`` are saved. Pass None to disable disk
            persistence.
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        learning_rate: AdamW learning rate.
        weight_decay: AdamW L2 regularization weight.
        context_dropout: Independent probability in [0.0, 1.0) of replacing
            ``country_idx`` or ``month`` entries with ``PAD_UNK_IDX`` (0) in
            each training mini-batch.
        max_history_len: History sequence padding length.
        history_aggregation: Purchase history pooling mode passed to
            ``DCNConfig`` ("target_attention" or "mean").
        eval_k: Rank cutoff K for HitRate@K and NDCG@K.
        num_eval_negatives: Number of negatives sampled per test positive.
        seed: Random seed for deterministic training and evaluation.
        enable_mlflow: Whether to record the run in MLflow.
        mlflow_experiment_name: Target MLflow experiment name.
        mlflow_tracking_uri: Optional MLflow tracking URI.

    Returns:
        Dictionary containing:
            - "model": Trained DCNRanker.
            - "popularity_ranker": Fitted PopularityRanker.
            - "training_history": Dict of per-epoch training losses.
            - "metrics": Offline benchmark metrics comparing both models.
            - "artifact_paths": List of persisted artifact file Paths.
            - "mlflow_run_id": MLflow run ID if enable_mlflow=True, else None.
    """
    validate_positive_int(epochs, "epochs")
    validate_positive_int(batch_size, "batch_size")
    validate_real_number(learning_rate, "learning_rate")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be > 0.0, got {learning_rate}")
    validate_real_number(weight_decay, "weight_decay")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0.0, got {weight_decay}")
    _validate_context_dropout(context_dropout)
    validate_positive_int(max_history_len, "max_history_len")
    if not isinstance(history_aggregation, str):
        raise TypeError(f"history_aggregation must be a str, got {type(history_aggregation)}")
    if history_aggregation not in VALID_HISTORY_AGGREGATIONS:
        raise ValueError(
            f"history_aggregation must be one of {sorted(VALID_HISTORY_AGGREGATIONS)}, got {history_aggregation!r}"
        )
    validate_positive_int(eval_k, "eval_k")
    validate_positive_int(num_eval_negatives, "num_eval_negatives")
    validate_real_number(min_ndcg_lift, "min_ndcg_lift")
    validate_int(seed, "seed")
    if not isinstance(enable_mlflow, bool):
        raise TypeError(f"enable_mlflow must be a bool, got {type(enable_mlflow)}")
    if enable_mlflow:
        if not isinstance(mlflow_experiment_name, str) or not mlflow_experiment_name.strip():
            raise ValueError("mlflow_experiment_name must be a non-empty string")
        if mlflow_tracking_uri is not None:
            if not isinstance(mlflow_tracking_uri, (str, Path)):
                raise TypeError(f"mlflow_tracking_uri must be a str, Path, or None, got {type(mlflow_tracking_uri)}")
            if not str(mlflow_tracking_uri).strip():
                raise ValueError("mlflow_tracking_uri cannot be empty or whitespace")

    validated_artifacts_dir = validate_artifacts_dir(artifacts_dir) if artifacts_dir is not None else None

    features_computed_here = feature_outputs is None
    if features_computed_here:
        feature_start = time.perf_counter()
        logger.info("Running feature engineering pipeline...")
        feature_outputs = run_feature_pipeline(
            max_history_len=max_history_len,
            seed=seed,
            artifacts_dir=validated_artifacts_dir,
        )
        logger.info(
            "Feature pipeline completed in %.2fs (train=%d, test=%d, items=%d, countries=%d)",
            time.perf_counter() - feature_start,
            len(feature_outputs["train_ranking"]),
            len(feature_outputs["test_ranking"]),
            len(feature_outputs["mappings"]["item_to_idx"]),
            len(feature_outputs["mappings"]["country_to_idx"]),
        )
    else:
        if not isinstance(feature_outputs, dict):
            raise TypeError(f"feature_outputs must be a dict or None, got {type(feature_outputs)}")
        missing_keys = FEATURE_OUTPUT_REQUIRED_KEYS - set(feature_outputs.keys())
        if missing_keys:
            raise ValueError(f"feature_outputs is missing required keys: {missing_keys}")

    train_ranking_df = feature_outputs["train_ranking"]
    test_ranking_df = feature_outputs["test_ranking"]
    popularity_df = feature_outputs["popularity"]
    mappings = feature_outputs["mappings"]

    validate_mappings_dict(mappings, require_unique_indices=True)

    popularity_ranker = PopularityRanker(popularity_df)
    config = DCNConfig(
        num_items=max(mappings["item_to_idx"].values(), default=0),
        num_countries=max(mappings["country_to_idx"].values(), default=0),
        history_aggregation=history_aggregation,
    )
    validate_dcn_config(config)
    training_params = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "context_dropout": context_dropout,
        "max_history_len": max_history_len,
        "eval_k": eval_k,
        "num_eval_negatives": num_eval_negatives,
        "seed": seed,
    }

    def _run_evaluation_and_persist(
        trained_model: DCNRanker,
    ) -> tuple[dict[str, dict[str, float]], PromotionDecision, list[Path]]:
        eval_start = time.perf_counter()
        logger.info("Evaluating Popularity Baseline vs. DCN (k=%d, negatives=%d)...", eval_k, num_eval_negatives)
        eval_metrics = evaluate_ranking_models(
            test_ranking_df=test_ranking_df,
            dcn_model=trained_model,
            popularity_ranker=popularity_ranker,
            mappings=mappings,
            k=eval_k,
            num_eval_negatives=num_eval_negatives,
            max_history_len=max_history_len,
            seed=seed,
        )
        promotion = evaluate_promotion_gate(eval_metrics, min_ndcg_lift=min_ndcg_lift)
        logger.info(
            "Evaluation completed in %.2fs - Popularity HitRate@%d=%.4f NDCG@%d=%.4f | "
            "DCN HitRate@%d=%.4f NDCG@%d=%.4f BCE=%.4f | champion=%s (lift=%.4f)",
            time.perf_counter() - eval_start,
            eval_k,
            eval_metrics["popularity"]["hit_rate_at_k"],
            eval_k,
            eval_metrics["popularity"]["ndcg_at_k"],
            eval_k,
            eval_metrics["dcn"]["hit_rate_at_k"],
            eval_k,
            eval_metrics["dcn"]["ndcg_at_k"],
            eval_metrics["dcn"]["bce_loss"],
            promotion.champion_model,
            promotion.lift,
        )
        if not promotion.dcn_promoted:
            logger.warning(
                "DCN underperformed Popularity baseline (ndcg_lift=%.4f <= %.4f); auto serving demoted to popularity",
                promotion.lift,
                promotion.min_lift,
            )

        persisted_paths: list[Path] = []
        if validated_artifacts_dir is not None:
            persisted_paths = _persist_run_artifacts(
                validated_artifacts_dir,
                trained_model,
                eval_metrics,
                feature_outputs,
                features_already_persisted=features_computed_here,
                promotion=promotion,
            )
            logger.info("Saved %d artifacts to %s", len(persisted_paths), validated_artifacts_dir)
        return eval_metrics, promotion, persisted_paths

    mlflow_run_id: str | None = None
    if enable_mlflow:
        shared_params = _serialize_mlflow_params(
            {key: value for key, value in training_params.items() if key in SHARED_EVAL_PARAM_KEYS}
        )
        dcn_params = _serialize_mlflow_params({**asdict(config), **training_params})

        if mlflow_tracking_uri is not None:
            mlflow.set_tracking_uri(str(mlflow_tracking_uri))
        mlflow.set_experiment(mlflow_experiment_name)

        with mlflow.start_run(run_name=PARENT_RUN_NAME) as parent_run:
            mlflow_run_id = parent_run.info.run_id
            mlflow.set_tags({"run_role": "pipeline"})
            mlflow.log_params(shared_params)
            logger.info("Started MLflow parent run %s (%s)", PARENT_RUN_NAME, mlflow_run_id)

            dcn_run_name, dcn_model_type = MODEL_RUN_METADATA["dcn"]
            with mlflow.start_run(run_name=dcn_run_name, nested=True):
                mlflow.set_tags({"run_role": "model", "model_type": dcn_model_type})
                mlflow.log_params(dcn_params)

                model, training_history = train_dcn_model(
                    train_ranking_df=train_ranking_df,
                    config=config,
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    context_dropout=context_dropout,
                    max_history_len=max_history_len,
                    seed=seed,
                    on_epoch_end=lambda epoch, loss: mlflow.log_metric("train_loss", loss, step=epoch),
                )
                metrics, promotion, saved_artifact_paths = _run_evaluation_and_persist(model)
                shared_artifacts, model_artifacts_by_name = _partition_artifacts_by_run(saved_artifact_paths)

                mlflow.log_metrics(metrics["dcn"])
                for path in model_artifacts_by_name.get("dcn", []):
                    mlflow.log_artifact(str(path))

            pop_run_name, pop_model_type = MODEL_RUN_METADATA["popularity"]
            with mlflow.start_run(run_name=pop_run_name, nested=True):
                mlflow.set_tags({"run_role": "model", "model_type": pop_model_type})
                mlflow.log_params(shared_params)
                mlflow.log_metrics(metrics["popularity"])
                for path in model_artifacts_by_name.get("popularity", []):
                    mlflow.log_artifact(str(path))

            mlflow.set_tags(_build_promotion_tags(promotion))
            parent_lift_metrics = _compute_parent_lift_metrics(metrics)
            if parent_lift_metrics:
                mlflow.log_metrics(parent_lift_metrics)
            for path in shared_artifacts:
                mlflow.log_artifact(str(path))
            logger.info("Finished MLflow run %s", mlflow_run_id)
    else:
        model, training_history = train_dcn_model(
            train_ranking_df=train_ranking_df,
            config=config,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            context_dropout=context_dropout,
            max_history_len=max_history_len,
            seed=seed,
        )
        metrics, promotion, saved_artifact_paths = _run_evaluation_and_persist(model)

    return {
        "model": model,
        "popularity_ranker": popularity_ranker,
        "training_history": training_history,
        "metrics": metrics,
        "promotion": asdict(promotion),
        "artifact_paths": saved_artifact_paths,
        "mlflow_run_id": mlflow_run_id,
    }


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    results = main()
    print("Training History:")
    print(json.dumps(results["training_history"], indent=2))
    print("\nOffline Evaluation Metrics (Popularity Baseline vs. DCN):")
    print(json.dumps(results["metrics"], indent=2))
    if results["artifact_paths"]:
        print("\nSaved Artifacts:")
        for artifact in results["artifact_paths"]:
            print(f"  - {artifact}")
    if results["mlflow_run_id"] is not None:
        print(f"\nMLflow Run ID: {results['mlflow_run_id']}")
