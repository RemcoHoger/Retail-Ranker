"""Unit and orchestration tests for Dagster definitions in ``infra.dagster``."""

from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import time
from unittest.mock import MagicMock, patch

from dagster import AssetKey, Backoff, FilesystemIOManager, build_asset_context, materialize
from dagster._core.errors import DagsterMaxRetriesExceededError
import polars as pl
import pytest

from infra.dagster import defs
import infra.dagster.assets as dagster_assets
from infra.dagster.assets import (
    DEFAULT_ASSET_RETRY_POLICY,
    cleaned_transactions,
    evaluation_metrics,
    ranking_features,
    trained_ranker,
)
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from retail_ranker.models import DCNConfig
from retail_ranker.training import DEFAULT_CONTEXT_DROPOUT


def _make_fake_features() -> dict[str, object]:
    """Build a minimal valid feature dictionary matching ``features.main`` output."""
    return {
        "train_ranking": pl.DataFrame({"label": [1, 0]}),
        "test_ranking": pl.DataFrame({"label": [1]}),
        "popularity": pl.DataFrame(
            {
                "country": ["UK", "__GLOBAL__"],
                "stock_code": ["A1", "A1"],
                "popularity_score": [1.0, 1.0],
            }
        ),
        "mappings": {
            "item_to_idx": {"A1": 1, "B2": 2},
            "country_to_idx": {"UK": 1},
        },
        "customer_histories": pl.DataFrame({"customer_id": [1]}),
    }


def test_definitions_registers_expected_assets_and_dependencies() -> None:
    """Verify Dagster Definitions exposes all four assets, groups, and upstream edges."""
    asset_graph = defs.resolve_asset_graph()
    asset_keys = {key.to_user_string() for key in asset_graph.get_all_asset_keys()}
    assert asset_keys == {
        "cleaned_transactions",
        "ranking_features",
        "trained_ranker",
        "evaluation_metrics",
    }

    cleaned_node = asset_graph.get(AssetKey("cleaned_transactions"))
    features_node = asset_graph.get(AssetKey("ranking_features"))
    trained_node = asset_graph.get(AssetKey("trained_ranker"))
    eval_node = asset_graph.get(AssetKey("evaluation_metrics"))

    for node in (cleaned_node, features_node, trained_node, eval_node):
        assert node.group_name == "retail_ranker"

    for asset_def in (cleaned_transactions, ranking_features, trained_ranker, evaluation_metrics):
        assert asset_def.op.retry_policy == DEFAULT_ASSET_RETRY_POLICY
        assert asset_def.op.retry_policy.max_retries == 2
        assert asset_def.op.retry_policy.backoff == Backoff.EXPONENTIAL

    assert cleaned_node.parent_keys == set()
    assert features_node.parent_keys == {AssetKey("cleaned_transactions")}
    assert trained_node.parent_keys == {AssetKey("ranking_features")}
    assert eval_node.parent_keys == {AssetKey("ranking_features"), AssetKey("trained_ranker")}
    assert isinstance(defs.resources["io_manager"], FilesystemIOManager)
    assert not hasattr(dagster_assets, "defs")


def test_cleaned_transactions_asset_calls_data_pipeline_and_records_metadata() -> None:
    """Verify ``cleaned_transactions`` delegates to ``data.main`` and logs metadata."""
    expected_df = pl.DataFrame({"invoice": ["100"], "stock_code": ["A1"]})
    context = build_asset_context()

    with patch("infra.dagster.assets.run_data_pipeline", return_value=expected_df) as mock_run:
        result = cleaned_transactions(context)

    mock_run.assert_called_once_with()
    assert result.equals(expected_df)
    metadata = context.get_output_metadata("result")
    assert metadata["num_rows"] == 1
    assert metadata["columns"].value == ["invoice", "stock_code"]


def test_cleaned_transactions_handles_empty_dataframe() -> None:
    """Verify ``cleaned_transactions`` records zero rows when data pipeline returns empty."""
    empty_df = pl.DataFrame(schema={"invoice": pl.Utf8, "stock_code": pl.Utf8})
    context = build_asset_context()

    with patch("infra.dagster.assets.run_data_pipeline", return_value=empty_df):
        result = cleaned_transactions(context)

    assert len(result) == 0
    metadata = context.get_output_metadata("result")
    assert metadata["num_rows"] == 0
    assert metadata["columns"].value == ["invoice", "stock_code"]


def test_ranking_features_asset_calls_feature_pipeline_and_records_metadata() -> None:
    """Verify ``ranking_features`` delegates to ``features.main`` without writing to ``models/``."""
    cleaned_df = pl.DataFrame({"invoice": ["100"], "stock_code": ["A1"]})
    fake_features = _make_fake_features()
    context = build_asset_context()

    with patch("infra.dagster.assets.run_feature_pipeline", return_value=fake_features) as mock_run:
        result = ranking_features(context, cleaned_df)

    mock_run.assert_called_once_with(df=cleaned_df, artifacts_dir=None)
    assert result is fake_features
    metadata = context.get_output_metadata("result")
    assert metadata["train_rows"] == 2
    assert metadata["test_rows"] == 1
    assert metadata["num_items"] == 2
    assert metadata["num_countries"] == 1


def test_trained_ranker_asset_trains_saves_checkpoint_and_returns_summary(tmp_path: Path) -> None:
    """Verify ``trained_ranker`` trains ``DCNRanker``, persists checkpoint, and logs metadata."""
    fake_features = _make_fake_features()
    fake_model = MagicMock()
    fake_history = {"train_loss": [0.6, 0.4]}
    saved_model_path = (tmp_path / "dcn_model.pt").resolve()
    context = build_asset_context()

    with (
        patch("infra.dagster.assets.train_dcn_model", return_value=(fake_model, fake_history)) as mock_train,
        patch("infra.dagster.assets.save_model_artifact", return_value=saved_model_path) as mock_save,
    ):
        result = trained_ranker(context, fake_features)

    mock_train.assert_called_once()
    train_kwargs = mock_train.call_args.kwargs
    assert train_kwargs["config"].num_items == 2
    assert train_kwargs["config"].num_countries == 1
    assert train_kwargs["context_dropout"] == DEFAULT_CONTEXT_DROPOUT
    mock_save.assert_called_once()

    assert result["model_path"] == str(saved_model_path)
    assert result["training_history"] == fake_history
    assert result["training_params"]["context_dropout"] == DEFAULT_CONTEXT_DROPOUT
    assert result["config"]["num_items"] == 2
    assert result["config"]["num_countries"] == 1

    metadata = context.get_output_metadata("result")
    assert metadata["model_path"] == str(saved_model_path)
    assert metadata["final_train_loss"] == pytest.approx(0.4)
    for filename in (
        POPULARITY_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    ):
        assert (tmp_path / filename).is_file()


def test_trained_ranker_does_not_overwrite_models_dir_on_training_failure(tmp_path: Path) -> None:
    """Verify mid-training failures leave pre-existing serving artifacts untouched."""
    fake_features = _make_fake_features()
    sentinel_mappings = tmp_path / MAPPINGS_ARTIFACT_FILENAME
    sentinel_mappings.write_text('{"sentinel": true}', encoding="utf-8")
    context = build_asset_context()

    with (
        patch("infra.dagster.assets.DEFAULT_ARTIFACTS_DIR", tmp_path),
        patch("infra.dagster.assets.train_dcn_model", side_effect=RuntimeError("boom")),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            trained_ranker(context, fake_features)

    assert sentinel_mappings.read_text(encoding="utf-8") == '{"sentinel": true}'
    assert not (tmp_path / POPULARITY_ARTIFACT_FILENAME).exists()


def test_trained_ranker_handles_empty_training_loss_history(tmp_path: Path) -> None:
    """Verify ``trained_ranker`` safely logs ``None`` if ``train_loss`` list is empty."""
    fake_features = _make_fake_features()
    saved_model_path = (tmp_path / "dcn_model.pt").resolve()
    context = build_asset_context()

    with (
        patch("infra.dagster.assets.train_dcn_model", return_value=(MagicMock(), {"train_loss": []})),
        patch("infra.dagster.assets.save_model_artifact", return_value=saved_model_path),
    ):
        trained_ranker(context, fake_features)

    metadata = context.get_output_metadata("result")
    assert metadata["final_train_loss"] is None


def test_evaluation_metrics_loads_model_evaluates_persists_and_logs_mlflow(tmp_path: Path) -> None:
    """Verify ``evaluation_metrics`` runs evaluation, writes ``metrics.json``, and logs MLflow."""
    fake_features = _make_fake_features()
    model_path = (tmp_path / "dcn_model.pt").resolve()
    model_path.write_bytes(b"checkpoint")
    for filename in (
        POPULARITY_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    ):
        (tmp_path / filename).write_text("placeholder", encoding="utf-8")

    trained_summary = {
        "model_path": str(model_path),
        "config": asdict(DCNConfig(num_items=2, num_countries=1)),
        "training_history": {"train_loss": [0.5]},
        "training_params": {"epochs": 1, "batch_size": 32, "max_history_len": 10, "seed": 42},
    }
    fake_metrics = {
        "popularity": {"hit_rate_at_k": 0.5, "ndcg_at_k": 0.4},
        "dcn": {"hit_rate_at_k": 0.8, "ndcg_at_k": 0.7, "bce_loss": 0.3},
    }
    fake_model = MagicMock()
    context = build_asset_context()

    with (
        patch("infra.dagster.assets.load_model_artifact", return_value=fake_model) as mock_load,
        patch("infra.dagster.assets.evaluate_ranking_models", return_value=fake_metrics) as mock_eval,
        patch("infra.dagster.assets.log_experiment_to_mlflow", return_value="run-456") as mock_mlflow,
    ):
        result = evaluation_metrics(context, fake_features, trained_summary)

    mock_load.assert_called_once_with(model_path)
    mock_eval.assert_called_once()
    assert mock_eval.call_args.kwargs["dcn_model"] is fake_model

    metrics_path = (tmp_path / "metrics.json").resolve()
    assert metrics_path.is_file()
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == fake_metrics

    mock_mlflow.assert_called_once()
    logged_paths = mock_mlflow.call_args.kwargs["artifact_paths"]
    assert len(logged_paths) == 5
    assert model_path in logged_paths
    assert metrics_path in logged_paths

    assert result == {
        "metrics": fake_metrics,
        "metrics_path": str(metrics_path),
        "mlflow_run_id": "run-456",
    }
    metadata = context.get_output_metadata("result")
    assert metadata["mlflow_run_id"] == "run-456"
    assert metadata["metrics"].value == fake_metrics


def test_evaluation_metrics_handles_missing_optional_feature_artifacts(tmp_path: Path) -> None:
    """Verify ``evaluation_metrics`` still logs model and metrics when feature files are absent."""
    fake_features = _make_fake_features()
    model_path = (tmp_path / "dcn_model.pt").resolve()
    model_path.write_bytes(b"checkpoint")
    trained_summary = {
        "model_path": str(model_path),
        "config": asdict(DCNConfig(num_items=2, num_countries=1)),
        "training_history": {"train_loss": [0.5]},
        "training_params": {"epochs": 1, "batch_size": 32, "max_history_len": 10, "seed": 42},
    }
    fake_metrics = {
        "popularity": {"hit_rate_at_k": 0.5, "ndcg_at_k": 0.4},
        "dcn": {"hit_rate_at_k": 0.6, "ndcg_at_k": 0.5, "bce_loss": 0.4},
    }
    context = build_asset_context()

    with (
        patch("infra.dagster.assets.load_model_artifact", return_value=MagicMock()),
        patch("infra.dagster.assets.evaluate_ranking_models", return_value=fake_metrics),
        patch("infra.dagster.assets.log_experiment_to_mlflow", return_value="run-789") as mock_mlflow,
    ):
        evaluation_metrics(context, fake_features, trained_summary)

    logged_paths = mock_mlflow.call_args.kwargs["artifact_paths"]
    assert len(logged_paths) == 2


def test_materialize_end_to_end_passes_outputs_across_all_four_assets(tmp_path: Path) -> None:
    """Verify full Dagster ``materialize`` execution across all four assets."""
    cleaned_df = pl.DataFrame({"invoice": ["100"], "stock_code": ["A1"]})
    fake_features = _make_fake_features()
    model_path = (tmp_path / "dcn_model.pt").resolve()
    model_path.write_bytes(b"checkpoint")
    fake_metrics = {
        "popularity": {"hit_rate_at_k": 0.5, "ndcg_at_k": 0.4},
        "dcn": {"hit_rate_at_k": 0.9, "ndcg_at_k": 0.8, "bce_loss": 0.25},
    }

    with (
        patch("infra.dagster.assets.run_data_pipeline", return_value=cleaned_df) as mock_data,
        patch("infra.dagster.assets.run_feature_pipeline", return_value=fake_features) as mock_features,
        patch("infra.dagster.assets.train_dcn_model", return_value=(MagicMock(), {"train_loss": [0.4]})),
        patch("infra.dagster.assets.save_model_artifact", return_value=model_path),
        patch("infra.dagster.assets.load_model_artifact", return_value=MagicMock()),
        patch("infra.dagster.assets.evaluate_ranking_models", return_value=fake_metrics),
        patch("infra.dagster.assets.log_experiment_to_mlflow", return_value="run-e2e"),
    ):
        result = materialize(
            [cleaned_transactions, ranking_features, trained_ranker, evaluation_metrics],
        )

    assert result.success
    mock_data.assert_called_once_with()
    assert mock_features.call_args.kwargs["df"].equals(cleaned_df)

    eval_output = result.output_for_node("evaluation_metrics")
    assert eval_output == {
        "metrics": fake_metrics,
        "metrics_path": str((tmp_path / "metrics.json").resolve()),
        "mlflow_run_id": "run-e2e",
    }


@contextmanager
def _patch_virtual_clock():
    """Patch ``time.time`` and ``time.sleep`` so Dagster backoff retries advance instantly."""
    state = {"now": time.time()}
    sleeps: list[float] = []

    def _fake_time() -> float:
        return state["now"]

    def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        state["now"] += seconds + 1e-3

    with patch("time.time", side_effect=_fake_time), patch("time.sleep", side_effect=_fake_sleep):
        yield sleeps


def test_materialize_propagates_upstream_pipeline_failure() -> None:
    """Verify upstream exceptions exhaust retries and fail without invoking downstream stages."""
    with (
        _patch_virtual_clock() as sleeps,
        patch("infra.dagster.assets.run_data_pipeline", side_effect=ValueError("corrupt parquet")) as mock_data,
        patch("infra.dagster.assets.run_feature_pipeline") as mock_features,
        patch("infra.dagster.assets.train_dcn_model") as mock_train,
        patch("infra.dagster.assets.evaluate_ranking_models") as mock_eval,
    ):
        with pytest.raises(DagsterMaxRetriesExceededError, match="corrupt parquet"):
            materialize(
                [cleaned_transactions, ranking_features, trained_ranker, evaluation_metrics],
                raise_on_error=True,
            )

    assert mock_data.call_count == 3
    assert len(sleeps) == 2
    mock_features.assert_not_called()
    mock_train.assert_not_called()
    mock_eval.assert_not_called()


def test_materialize_retries_transient_failure_and_succeeds() -> None:
    """Verify transient asset errors are retried automatically according to ``RetryPolicy``."""
    expected_df = pl.DataFrame({"invoice": ["100"], "stock_code": ["A1"]})
    with (
        _patch_virtual_clock() as sleeps,
        patch(
            "infra.dagster.assets.run_data_pipeline",
            side_effect=[RuntimeError("transient glitch"), expected_df],
        ) as mock_data,
    ):
        result = materialize([cleaned_transactions])

    assert result.success
    assert mock_data.call_count == 2
    assert len(sleeps) == 1
    assert result.output_for_node("cleaned_transactions").equals(expected_df)
