"""Unit and orchestration tests for Dagster definitions in ``infra.dagster``."""

from contextlib import contextmanager
import json
from pathlib import Path
import time
from unittest.mock import MagicMock, patch

from dagster import AssetCheckSeverity, AssetKey, Backoff, FilesystemIOManager, build_asset_context, materialize
from dagster._core.errors import DagsterMaxRetriesExceededError
import polars as pl
import pytest

from infra.dagster import defs
import infra.dagster.assets as dagster_assets
from infra.dagster.assets import (
    DEFAULT_ASSET_RETRY_POLICY,
    STAGING_SUBDIR_NAME,
    cleaned_transactions,
    dcn_beats_popularity_baseline,
    evaluation_metrics,
    ranking_features,
    trained_ranker,
)
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from retail_ranker.models import MODEL_ARTIFACT_FILENAME
from retail_ranker.training import METRICS_ARTIFACT_FILENAME, PROMOTION_ARTIFACT_FILENAME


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
    assert len(list(defs.asset_checks or [])) == 1
    assert not hasattr(dagster_assets, "defs")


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


def _make_fake_features(*, include_histories: bool = True) -> dict[str, object]:
    """Build a minimal feature dictionary for Dagster asset unit tests."""
    payload: dict[str, object] = {
        "train_ranking": pl.DataFrame({"label": [1, 0]}),
        "test_ranking": pl.DataFrame({"label": [1]}),
        "popularity": pl.DataFrame(
            {"country": ["UK", "__GLOBAL__"], "stock_code": ["A1", "A1"], "popularity_score": [1.0, 1.0]}
        ),
        "mappings": {"item_to_idx": {"A1": 1}, "country_to_idx": {"UK": 1}},
    }
    if include_histories:
        payload["customer_histories"] = pl.DataFrame({"customer_id": [1]})
    return payload


def test_trained_ranker_stages_checkpoint_and_evaluation_metrics_handles_promotion_and_demotion(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify staged checkpointing, promotion gate persistence, optional histories, and asset check."""
    fake_features = _make_fake_features(include_histories=False)
    artifacts_dir = tmp_path / "models"
    staged_path = (artifacts_dir / STAGING_SUBDIR_NAME / MODEL_ARTIFACT_FILENAME).resolve()
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    staged_path.write_bytes(b"staged-checkpoint")

    with (
        patch.object(dagster_assets, "DEFAULT_ARTIFACTS_DIR", artifacts_dir),
        patch("infra.dagster.assets.train_dcn_model", return_value=(MagicMock(), {"train_loss": []})),
        patch("infra.dagster.assets.save_model_artifact", return_value=staged_path),
    ):
        trained_out = trained_ranker(build_asset_context(), fake_features)

    assert Path(trained_out["model_path"]) == staged_path
    assert not (artifacts_dir / MODEL_ARTIFACT_FILENAME).exists()

    demoted_metrics = {
        "popularity": {"hit_rate_at_k": 0.8, "ndcg_at_k": 0.6},
        "dcn": {"hit_rate_at_k": 0.4, "ndcg_at_k": 0.2, "bce_loss": 0.7},
    }
    with (
        patch("infra.dagster.assets.load_model_artifact", return_value=MagicMock()),
        patch("infra.dagster.assets.evaluate_ranking_models", return_value=demoted_metrics),
        patch("infra.dagster.assets.log_experiment_to_mlflow", return_value="run-demoted") as mock_mlflow,
    ):
        eval_out = evaluation_metrics(build_asset_context(), fake_features, trained_out)

    assert eval_out["promotion"]["champion_model"] == "popularity"
    assert eval_out["promotion"]["dcn_promoted"] is False
    assert (artifacts_dir / MODEL_ARTIFACT_FILENAME).read_bytes() == b"staged-checkpoint"
    assert (artifacts_dir / METRICS_ARTIFACT_FILENAME).is_file()
    assert (
        json.loads((artifacts_dir / PROMOTION_ARTIFACT_FILENAME).read_text(encoding="utf-8"))["dcn_promoted"] is False
    )
    assert "auto serving demoted to popularity" in capsys.readouterr().err
    assert mock_mlflow.call_args.kwargs["promotion"].dcn_promoted is False
    assert {Path(p).name for p in mock_mlflow.call_args.kwargs["artifact_paths"]} == {
        MODEL_ARTIFACT_FILENAME,
        METRICS_ARTIFACT_FILENAME,
        PROMOTION_ARTIFACT_FILENAME,
    }
    assert not (artifacts_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME).exists()
    assert not (artifacts_dir / MAPPINGS_ARTIFACT_FILENAME).exists()
    assert not (artifacts_dir / POPULARITY_ARTIFACT_FILENAME).exists()

    warn_check = dcn_beats_popularity_baseline(eval_out)
    assert warn_check.passed is False
    assert warn_check.severity == AssetCheckSeverity.WARN

    pass_check = dcn_beats_popularity_baseline(
        {
            "promotion": {
                "champion_model": "dcn",
                "dcn_promoted": True,
                "dcn_score": 0.7,
                "popularity_score": 0.4,
                "lift": 0.3,
                "min_lift": 0.0,
            }
        }
    )
    assert pass_check.passed is True
