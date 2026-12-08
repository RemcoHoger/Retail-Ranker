"""Unit and orchestration tests for Dagster definitions in ``infra.dagster``."""

from contextlib import contextmanager
import time
from unittest.mock import patch

from dagster import AssetKey, Backoff, FilesystemIOManager, materialize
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
