"""Dagster asset definitions wrapping the ``retail_ranker`` ML pipeline.

This module exposes the offline data, feature engineering, model training, and
evaluation stages of ``retail_ranker`` as four Dagster software-defined assets:

    cleaned_transactions -> ranking_features -> trained_ranker -> evaluation_metrics
                                             \\-------------------^

Dependencies:
    - ``dagster`` for asset definitions and execution context metadata.
    - ``polars`` for typed DataFrame exchange between upstream assets.
    - ``retail_ranker.data``, ``retail_ranker.features``, ``retail_ranker.models``,
      ``retail_ranker.training``, and ``retail_ranker.evaluation`` for the
      underlying pipeline logic.

Maintainer notes:
    - ``trained_ranker`` persists the PyTorch checkpoint via
      ``save_model_artifact`` and returns a serializable summary dictionary
      rather than returning a raw ``DCNRanker`` module through Dagster's pickle
      IO manager.
    - ``evaluation_metrics`` loads the saved checkpoint via
      ``load_model_artifact``, benchmarks against ``PopularityRanker``, writes
      ``metrics.json``, and logs the nested run to MLflow via
      ``log_experiment_to_mlflow``.
"""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from dagster import AssetExecutionContext, Backoff, MetadataValue, RetryPolicy, asset
import polars as pl

from retail_ranker.data import main as run_data_pipeline
from retail_ranker.evaluation import (
    DEFAULT_EVAL_K,
    DEFAULT_NUM_EVAL_NEGATIVES,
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
    DCNConfig,
    PopularityRanker,
    load_model_artifact,
    save_model_artifact,
)
from retail_ranker.training import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONTEXT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_RANDOM_SEED,
    DEFAULT_WEIGHT_DECAY,
    METRICS_ARTIFACT_FILENAME,
    log_experiment_to_mlflow,
    train_dcn_model,
)

_SERVING_FEATURE_ARTIFACT_FILENAMES = (
    POPULARITY_ARTIFACT_FILENAME,
    MAPPINGS_ARTIFACT_FILENAME,
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
)
DEFAULT_ASSET_RETRY_POLICY = RetryPolicy(
    max_retries=2,
    delay=2,
    backoff=Backoff.EXPONENTIAL,
)


def _collect_existing_artifact_paths(artifacts_dir: Path, model_path: Path, metrics_path: Path) -> list[Path]:
    """Collect persisted model, metrics, and serving feature artifact paths.

    Args:
        artifacts_dir: Directory containing persisted pipeline artifacts.
        model_path: Resolved path to the saved model checkpoint.
        metrics_path: Resolved path to the saved evaluation metrics JSON.

    Returns:
        Ordered list of existing resolved artifact file paths.
    """
    artifact_paths: list[Path] = [model_path.resolve(), metrics_path.resolve()]
    for filename in _SERVING_FEATURE_ARTIFACT_FILENAMES:
        candidate = (artifacts_dir / filename).resolve()
        if candidate.is_file():
            artifact_paths.append(candidate)
    return artifact_paths


@asset(group_name="retail_ranker", retry_policy=DEFAULT_ASSET_RETRY_POLICY)
def cleaned_transactions(context: AssetExecutionContext) -> pl.DataFrame:
    """Load and clean raw retail transaction records.

    Args:
        context: Dagster execution context used to attach materialization metadata.

    Returns:
        Deduplicated, schema-cleaned Polars DataFrame of retail transactions.
    """
    cleaned_df = run_data_pipeline()
    context.add_output_metadata(
        {
            "num_rows": len(cleaned_df),
            "columns": MetadataValue.json(cleaned_df.columns),
        }
    )
    return cleaned_df


@asset(group_name="retail_ranker", retry_policy=DEFAULT_ASSET_RETRY_POLICY)
def ranking_features(
    context: AssetExecutionContext,
    cleaned_transactions: pl.DataFrame,
) -> dict[str, Any]:
    """Build train/test ranking datasets, popularity baseline, and ID mappings.

    Returns all feature tables through Dagster's IO manager without writing to
    ``DEFAULT_ARTIFACTS_DIR`` so a downstream training failure cannot leave
    partially updated serving artifacts on disk.

    Args:
        context: Dagster execution context used to attach materialization metadata.
        cleaned_transactions: Output DataFrame from ``cleaned_transactions``.

    Returns:
        Feature dictionary containing ``train_ranking``, ``test_ranking``,
        ``popularity``, ``mappings``, and ``customer_histories``.
    """
    feature_outputs = run_feature_pipeline(
        df=cleaned_transactions,
        artifacts_dir=None,
    )
    mappings = feature_outputs["mappings"]
    context.add_output_metadata(
        {
            "train_rows": len(feature_outputs["train_ranking"]),
            "test_rows": len(feature_outputs["test_ranking"]),
            "num_items": len(mappings["item_to_idx"]),
            "num_countries": len(mappings["country_to_idx"]),
        }
    )
    return feature_outputs


@asset(group_name="retail_ranker", retry_policy=DEFAULT_ASSET_RETRY_POLICY)
def trained_ranker(
    context: AssetExecutionContext,
    ranking_features: dict[str, Any],
) -> dict[str, Any]:
    """Train ``DCNRanker`` on the ranking dataset and save its checkpoint to disk.

    Args:
        context: Dagster execution context used to attach materialization metadata.
        ranking_features: Output dictionary from ``ranking_features``.

    Returns:
        Serializable summary dictionary containing ``model_path``, ``config``,
        ``training_history``, and ``training_params``.
    """
    mappings = ranking_features["mappings"]
    config = DCNConfig(
        num_items=max(mappings["item_to_idx"].values(), default=0),
        num_countries=max(mappings["country_to_idx"].values(), default=0),
        history_aggregation=DEFAULT_HISTORY_AGGREGATION,
    )
    training_params = {
        "epochs": DEFAULT_EPOCHS,
        "batch_size": DEFAULT_BATCH_SIZE,
        "learning_rate": DEFAULT_LEARNING_RATE,
        "weight_decay": DEFAULT_WEIGHT_DECAY,
        "context_dropout": DEFAULT_CONTEXT_DROPOUT,
        "max_history_len": DEFAULT_MAX_HISTORY_LEN,
        "seed": DEFAULT_RANDOM_SEED,
    }

    model, training_history = train_dcn_model(
        train_ranking_df=ranking_features["train_ranking"], config=config, **training_params
    )
    model_path = save_model_artifact(model, Path(DEFAULT_ARTIFACTS_DIR) / MODEL_ARTIFACT_FILENAME)
    # Persist serving feature artifacts alongside the new checkpoint only after training succeeds.
    _save_serving_artifacts(
        model_path.parent,
        ranking_features["popularity"],
        ranking_features["mappings"],
        ranking_features["customer_histories"],
    )
    train_losses = training_history["train_loss"]

    context.add_output_metadata(
        {
            "model_path": str(model_path),
            "final_train_loss": float(train_losses[-1]) if train_losses else None,
            "epochs": DEFAULT_EPOCHS,
        }
    )
    return {
        "model_path": str(model_path),
        "config": asdict(config),
        "training_history": training_history,
        "training_params": training_params,
    }


@asset(group_name="retail_ranker", retry_policy=DEFAULT_ASSET_RETRY_POLICY)
def evaluation_metrics(
    context: AssetExecutionContext,
    ranking_features: dict[str, Any],
    trained_ranker: dict[str, Any],
) -> dict[str, Any]:
    """Benchmark ``DCNRanker`` against ``PopularityRanker`` and log to MLflow.

    Loads the trained checkpoint from ``trained_ranker["model_path"]``, computes
    offline HitRate@K, NDCG@K, and BCE loss on ``test_ranking``, persists
    ``metrics.json`` beside the model checkpoint, and logs the nested parent/child
    runs and artifacts to MLflow.

    Args:
        context: Dagster execution context used to attach materialization metadata.
        ranking_features: Output dictionary from ``ranking_features``.
        trained_ranker: Output dictionary from ``trained_ranker``.

    Returns:
        Serializable summary dictionary with ``metrics``, ``metrics_path``, and
        ``mlflow_run_id``.
    """
    model_path = Path(trained_ranker["model_path"])
    artifacts_dir = model_path.parent
    dcn_model = load_model_artifact(model_path)
    popularity_ranker = PopularityRanker(ranking_features["popularity"])

    metrics = evaluate_ranking_models(
        test_ranking_df=ranking_features["test_ranking"],
        dcn_model=dcn_model,
        popularity_ranker=popularity_ranker,
        mappings=ranking_features["mappings"],
        k=DEFAULT_EVAL_K,
        num_eval_negatives=DEFAULT_NUM_EVAL_NEGATIVES,
        max_history_len=DEFAULT_MAX_HISTORY_LEN,
        seed=DEFAULT_RANDOM_SEED,
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = (artifacts_dir / METRICS_ARTIFACT_FILENAME).resolve()
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

    eval_and_training_params = {
        **trained_ranker["training_params"],
        "eval_k": DEFAULT_EVAL_K,
        "num_eval_negatives": DEFAULT_NUM_EVAL_NEGATIVES,
    }
    artifact_paths = _collect_existing_artifact_paths(artifacts_dir, model_path, metrics_path)
    mlflow_run_id = log_experiment_to_mlflow(
        config=DCNConfig(**trained_ranker["config"]),
        training_params=eval_and_training_params,
        training_history=trained_ranker["training_history"],
        metrics=metrics,
        artifact_paths=artifact_paths,
    )

    context.add_output_metadata(
        {
            "metrics": MetadataValue.json(metrics),
            "metrics_path": str(metrics_path),
            "mlflow_run_id": mlflow_run_id,
        }
    )
    return {
        "metrics": metrics,
        "metrics_path": str(metrics_path),
        "mlflow_run_id": mlflow_run_id,
    }
