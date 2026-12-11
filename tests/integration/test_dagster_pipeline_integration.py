"""Unmocked Dagster asset materialization and fault-tolerance integration tests.

Exercises the full four-asset Dagster graph (``cleaned_transactions`` ->
``ranking_features`` -> ``trained_ranker`` -> ``evaluation_metrics``) through
real Polars cleaning, feature engineering, PyTorch DCN training, offline
evaluation, MLflow tracking, and FastAPI serving, plus ``FilesystemIOManager``
recovery after a simulated mid-training failure.
"""

import json
import math
from pathlib import Path
import time

from dagster import AssetCheckSeverity, FilesystemIOManager, materialize
from fastapi.testclient import TestClient
import mlflow
import polars as pl
import pytest

from configs.configs import APIConfig
import infra.dagster.assets as dagster_assets
from infra.dagster.assets import (
    cleaned_transactions,
    dcn_beats_popularity_baseline,
    evaluation_metrics,
    ranking_features,
    trained_ranker,
)
from retail_ranker.api import create_app
from retail_ranker.data import load_data as real_load_data, main as real_run_data_pipeline
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
    main as real_run_feature_pipeline,
)
from retail_ranker.models import MODEL_ARTIFACT_FILENAME
from retail_ranker.training import METRICS_ARTIFACT_FILENAME, PROMOTION_ARTIFACT_FILENAME
from scripts.generate_synthetic_models import generate_synthetic_serving_bundle


def _write_raw_retail_parquet(path: Path) -> Path:
    """Create a raw Online Retail II-shaped Parquet file with noise, guests, and returning customers."""
    raw_df = pl.DataFrame(
        {
            "Invoice": [
                " 489001 ",
                "489001",  # duplicate after whitespace trim
                "489001",
                "489002",
                "489003",
                "489004",
                "489005",
                "489006",
                "489007",
                "489008",
                "489008",
                "489009",  # anonymous guest
                "C500000",  # cancellation
                "489010",  # admin POST SKU
                "489011",  # test-split returning customer 1001
                "489012",  # test-split new customer 1004
            ],
            "StockCode": [
                "SKU_1",
                "SKU_1",
                "SKU_2",
                "SKU_2",
                "SKU_3",
                "SKU_4",
                "SKU_5",
                "SKU_6",
                "SKU_7",
                "SKU_8",
                "SKU_3",
                "SKU_1",
                "SKU_1",
                "POST",
                "SKU_2",
                "SKU_1",
            ],
            "Description": [
                "Item One",
                "Item One",
                "Item Two",
                "Item Two",
                "Item Three",
                "Item Four",
                "Item Five",
                "Item Six",
                "Item Seven",
                "Item Eight",
                "Item Three",
                "Item One",
                "Item One",
                "POSTAGE",
                "Item Two",
                "Item One",
            ],
            "Quantity": [2, 2, 1, 3, 1, 2, 1, 4, 2, 1, 1, 5, -1, 1, 2, 1],
            "InvoiceDate": [
                "01/05/2010 09:00",
                "01/05/2010 09:00",
                "01/05/2010 09:00",
                "02/10/2010 10:00",
                "03/15/2010 11:00",
                "04/12/2010 12:00",
                "05/18/2010 13:00",
                "06/20/2010 14:00",
                "07/04/2010 15:00",
                "08/09/2010 16:00",
                "08/09/2010 16:00",
                "09/01/2010 17:00",
                "09/02/2010 10:00",
                "09/03/2010 10:00",
                "11/10/2010 09:30",
                "12/01/2010 11:15",
            ],
            "Price": [5.0, 5.0, 3.5, 3.5, 4.0, 2.5, 6.0, 7.0, 3.0, 8.0, 4.0, 5.0, 5.0, 15.0, 3.5, 5.0],
            "Customer ID": [
                1001.0,
                1001.0,
                1001.0,
                1001.0,
                1002.0,
                1002.0,
                1003.0,
                1003.0,
                1001.0,
                1002.0,
                1002.0,
                None,
                1001.0,
                1001.0,
                1001.0,
                1004.0,
            ],
            "Country": [
                " United Kingdom ",
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
                "France",
                "France",
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
                "France",
                "France",
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
                "France",
            ],
            "fiscal_year": ["Year 2009-2010"] * 16,
        }
    )
    raw_df.write_parquet(path)
    return path


def _configure_isolated_dagster_paths(
    monkeypatch: pytest.MonkeyPatch,
    raw_parquet: Path,
    artifacts_dir: Path,
) -> None:
    """Redirect Dagster asset I/O paths and compact hyperparameters into ``tmp_path``."""
    monkeypatch.setattr("retail_ranker.data.load_data", lambda data_path=raw_parquet: real_load_data(data_path))
    monkeypatch.setattr(dagster_assets, "DEFAULT_ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(dagster_assets, "DEFAULT_EPOCHS", 1)
    monkeypatch.setattr(dagster_assets, "DEFAULT_BATCH_SIZE", 8)
    monkeypatch.setattr(dagster_assets, "DEFAULT_EVAL_K", 2)
    monkeypatch.setattr(dagster_assets, "DEFAULT_NUM_EVAL_NEGATIVES", 3)
    monkeypatch.setattr(dagster_assets, "DEFAULT_MAX_HISTORY_LEN", 5)


def test_unmocked_dagster_materialize_mlflow_and_fastapi_serving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_parquet = _write_raw_retail_parquet(tmp_path / "raw.parquet")
    artifacts_dir = tmp_path / "models"
    dagster_io_dir = tmp_path / "dagster_io"
    mlflow_uri = (tmp_path / "mlruns").resolve().as_uri()

    _configure_isolated_dagster_paths(monkeypatch, raw_parquet, artifacts_dir)
    previous_tracking_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(mlflow_uri)
    try:
        result = materialize(
            [cleaned_transactions, ranking_features, trained_ranker, evaluation_metrics, dcn_beats_popularity_baseline],
            resources={"io_manager": FilesystemIOManager(base_dir=str(dagster_io_dir))},
        )
        assert result.success

        for filename in (
            MODEL_ARTIFACT_FILENAME,
            METRICS_ARTIFACT_FILENAME,
            PROMOTION_ARTIFACT_FILENAME,
            POPULARITY_ARTIFACT_FILENAME,
            MAPPINGS_ARTIFACT_FILENAME,
            CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
        ):
            assert (artifacts_dir / filename).is_file(), f"Missing persisted artifact: {filename}"

        persisted_metrics = json.loads((artifacts_dir / METRICS_ARTIFACT_FILENAME).read_text(encoding="utf-8"))
        persisted_promotion = json.loads((artifacts_dir / PROMOTION_ARTIFACT_FILENAME).read_text(encoding="utf-8"))
        assert set(persisted_metrics.keys()) == {"dcn", "popularity"}
        for model_key in ("dcn", "popularity"):
            for metric_key in ("hit_rate_at_k", "ndcg_at_k"):
                value = persisted_metrics[model_key][metric_key]
                assert math.isfinite(value) and 0.0 <= value <= 1.0
        assert math.isfinite(persisted_metrics["dcn"]["bce_loss"]) and persisted_metrics["dcn"]["bce_loss"] >= 0.0

        eval_output = result.output_for_node("evaluation_metrics")
        assert eval_output["promotion"] == persisted_promotion
        check_evals = result.get_asset_check_evaluations()
        assert len(check_evals) == 1
        assert check_evals[0].passed is persisted_promotion["dcn_promoted"]
        run_id = eval_output["mlflow_run_id"]
        assert run_id is not None

        mlflow_client = mlflow.tracking.MlflowClient(tracking_uri=mlflow_uri)
        parent_run = mlflow_client.get_run(run_id)
        assert parent_run.data.tags["champion_model"] == persisted_promotion["champion_model"]
        assert parent_run.data.tags["dcn_promoted"] == str(persisted_promotion["dcn_promoted"]).lower()
        assert parent_run.data.metrics["hit_rate_lift_at_k"] == pytest.approx(
            persisted_metrics["dcn"]["hit_rate_at_k"] - persisted_metrics["popularity"]["hit_rate_at_k"]
        )
        assert parent_run.data.metrics["ndcg_lift_at_k"] == pytest.approx(
            persisted_metrics["dcn"]["ndcg_at_k"] - persisted_metrics["popularity"]["ndcg_at_k"]
        )
        parent_artifact_names = {a.path for a in mlflow_client.list_artifacts(run_id)}
        assert {
            METRICS_ARTIFACT_FILENAME,
            PROMOTION_ARTIFACT_FILENAME,
            MAPPINGS_ARTIFACT_FILENAME,
            CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
        }.issubset(parent_artifact_names)

        child_runs = mlflow_client.search_runs(
            experiment_ids=[parent_run.info.experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{run_id}'",
        )
        child_by_name = {run.info.run_name: run for run in child_runs}
        assert set(child_by_name.keys()) == {"dcn-ranker", "popularity-baseline"}

        dcn_run = child_by_name["dcn-ranker"]
        assert dcn_run.data.metrics["hit_rate_at_k"] == pytest.approx(persisted_metrics["dcn"]["hit_rate_at_k"])
        assert dcn_run.data.metrics["ndcg_at_k"] == pytest.approx(persisted_metrics["dcn"]["ndcg_at_k"])
        assert dcn_run.data.metrics["bce_loss"] == pytest.approx(persisted_metrics["dcn"]["bce_loss"])
        assert math.isfinite(dcn_run.data.metrics["train_loss"]) and dcn_run.data.metrics["train_loss"] >= 0.0
        assert MODEL_ARTIFACT_FILENAME in {a.path for a in mlflow_client.list_artifacts(dcn_run.info.run_id)}

        pop_run = child_by_name["popularity-baseline"]
        assert pop_run.data.metrics["hit_rate_at_k"] == pytest.approx(persisted_metrics["popularity"]["hit_rate_at_k"])
        assert pop_run.data.metrics["ndcg_at_k"] == pytest.approx(persisted_metrics["popularity"]["ndcg_at_k"])
        assert POPULARITY_ARTIFACT_FILENAME in {a.path for a in mlflow_client.list_artifacts(pop_run.info.run_id)}
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)

    app = create_app(config=APIConfig(artifacts_dir=str(artifacts_dir)))
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        expected_gauge = "1.0" if persisted_promotion["dcn_promoted"] else "0.0"
        assert f"serving_dcn_promoted {expected_gauge}" in client.get("/metrics").text

        auto_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 1001,
                "country": "United Kingdom",
                "month": 11,
                "candidate_stock_codes": ["SKU_1", "SKU_2", "UNSEEN_SKU"],
            },
        )
        assert auto_resp.status_code == 200
        assert auto_resp.json()["model_used"] == persisted_promotion["champion_model"]
        assert auto_resp.json()["is_cold_start"] is False

        dcn_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 1001,
                "country": "United Kingdom",
                "month": 11,
                "candidate_stock_codes": ["SKU_1", "SKU_2", "UNSEEN_SKU"],
                "strategy": "dcn",
            },
        )
        assert dcn_resp.status_code == 200
        dcn_body = dcn_resp.json()
        assert dcn_body["model_used"] == "dcn"
        assert dcn_body["is_cold_start"] is False
        assert [item["rank"] for item in dcn_body["items"]] == [1, 2, 3]
        dcn_scores = [item["score"] for item in dcn_body["items"]]
        assert dcn_scores == sorted(dcn_scores, reverse=True)
        assert all(0.0 < score < 1.0 for score in dcn_scores[:-1])
        assert dcn_body["items"][-1] == {"stock_code": "UNSEEN_SKU", "score": 0.0, "rank": 3}

        cold_resp = client.post(
            "/v1/rank",
            json={"country": "United Kingdom", "candidate_stock_codes": ["SKU_1", "SKU_2", "SKU_6"]},
        )
        assert cold_resp.status_code == 200
        cold_body = cold_resp.json()
        assert cold_body["model_used"] == "popularity"
        assert cold_body["is_cold_start"] is True
        cold_scores = [item["score"] for item in cold_body["items"]]
        assert cold_scores == sorted(cold_scores, reverse=True)
        assert [item["rank"] for item in cold_body["items"]] == [1, 2, 3]


def test_dagster_fault_tolerance_recovery_preserves_models_and_reuses_upstream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_parquet = _write_raw_retail_parquet(tmp_path / "raw_recovery.parquet")
    artifacts_dir = tmp_path / "models"
    dagster_io_dir = tmp_path / "dagster_io"
    mlflow_uri = (tmp_path / "mlruns").resolve().as_uri()

    # Seed an existing consistent v1 serving bundle to prove mid-training failure does not tear it.
    generate_synthetic_serving_bundle(artifacts_dir, seed=99)
    serving_filenames = (
        MODEL_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        POPULARITY_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    )
    v1_snapshots = {name: (artifacts_dir / name).read_bytes() for name in serving_filenames}

    _configure_isolated_dagster_paths(monkeypatch, raw_parquet, artifacts_dir)
    call_counts = {"data": 0, "features": 0}

    def _spy_data_pipeline() -> pl.DataFrame:
        call_counts["data"] += 1
        return real_run_data_pipeline()

    def _spy_feature_pipeline(**kwargs):
        call_counts["features"] += 1
        return real_run_feature_pipeline(**kwargs)

    monkeypatch.setattr(dagster_assets, "run_data_pipeline", _spy_data_pipeline)
    monkeypatch.setattr(dagster_assets, "run_feature_pipeline", _spy_feature_pipeline)

    fs_io_manager = FilesystemIOManager(base_dir=str(dagster_io_dir))
    real_train = dagster_assets.train_dcn_model

    def _failing_train(**_kwargs):
        raise RuntimeError("simulated mid-training OOM")

    previous_tracking_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(mlflow_uri)
    try:
        # Phase 1: upstream succeeds and persists to FilesystemIOManager; trained_ranker fails cleanly.
        virtual_now = [time.time()]

        def _fake_sleep(seconds: float) -> None:
            virtual_now[0] += seconds + 1e-3

        with monkeypatch.context() as retry_clock_ctx:
            retry_clock_ctx.setattr("time.time", lambda: virtual_now[0])
            retry_clock_ctx.setattr("time.sleep", _fake_sleep)
            retry_clock_ctx.setattr(dagster_assets, "train_dcn_model", _failing_train)
            failed_result = materialize(
                [cleaned_transactions, ranking_features, trained_ranker, evaluation_metrics],
                resources={"io_manager": fs_io_manager},
                raise_on_error=False,
            )
        assert not failed_result.success
        assert call_counts == {"data": 1, "features": 1}
        assert (dagster_io_dir / "ranking_features").is_file()

        # Pre-existing v1 serving bundle must remain completely intact (no torn writes).
        for name, expected_bytes in v1_snapshots.items():
            assert (artifacts_dir / name).read_bytes() == expected_bytes

        # Phase 2: restore training and re-materialize downstream assets only using persisted upstream IO.
        monkeypatch.setattr(dagster_assets, "train_dcn_model", real_train)
        recovery_result = materialize(
            [cleaned_transactions, ranking_features, trained_ranker, evaluation_metrics],
            selection=["trained_ranker", "evaluation_metrics"],
            resources={"io_manager": fs_io_manager},
        )
        assert recovery_result.success
        assert call_counts == {"data": 1, "features": 1}
        assert (artifacts_dir / METRICS_ARTIFACT_FILENAME).is_file()
        assert (artifacts_dir / MAPPINGS_ARTIFACT_FILENAME).read_bytes() != v1_snapshots[MAPPINGS_ARTIFACT_FILENAME]
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)

    # Recovered v2 bundle loads and serves cleanly in FastAPI.
    app = create_app(config=APIConfig(artifacts_dir=str(artifacts_dir)))
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 1001,
                "country": "United Kingdom",
                "candidate_stock_codes": ["SKU_1", "SKU_2"],
                "strategy": "dcn",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["model_used"] == "dcn"
        assert resp.json()["is_cold_start"] is False


def test_dagster_demotes_underperforming_dcn_in_mlflow_dagster_and_fastapi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_parquet = _write_raw_retail_parquet(tmp_path / "raw_demote.parquet")
    artifacts_dir = tmp_path / "models_demote"
    dagster_io_dir = tmp_path / "dagster_io_demote"
    mlflow_uri = (tmp_path / "mlruns_demote").resolve().as_uri()

    _configure_isolated_dagster_paths(monkeypatch, raw_parquet, artifacts_dir)
    monkeypatch.setattr(
        dagster_assets,
        "evaluate_ranking_models",
        lambda **_kwargs: {
            "popularity": {"hit_rate_at_k": 0.8, "ndcg_at_k": 0.7},
            "dcn": {"hit_rate_at_k": 0.3, "ndcg_at_k": 0.2, "bce_loss": 0.6},
        },
    )

    previous_tracking_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(mlflow_uri)
    try:
        result = materialize(
            [cleaned_transactions, ranking_features, trained_ranker, evaluation_metrics, dcn_beats_popularity_baseline],
            resources={"io_manager": FilesystemIOManager(base_dir=str(dagster_io_dir))},
        )
        assert result.success

        check_evals = result.get_asset_check_evaluations()
        assert len(check_evals) == 1
        assert check_evals[0].passed is False
        assert check_evals[0].severity == AssetCheckSeverity.WARN

        eval_output = result.output_for_node("evaluation_metrics")
        assert eval_output["promotion"]["dcn_promoted"] is False
        assert eval_output["promotion"]["champion_model"] == "popularity"

        mlflow_client = mlflow.tracking.MlflowClient(tracking_uri=mlflow_uri)
        parent_tags = mlflow_client.get_run(eval_output["mlflow_run_id"]).data.tags
        assert parent_tags["champion_model"] == "popularity"
        assert parent_tags["dcn_promoted"] == "false"
        assert parent_tags["quality_gate"] == "demoted"
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)

    app = create_app(config=APIConfig(artifacts_dir=str(artifacts_dir)))
    with TestClient(app) as client:
        assert "serving_dcn_promoted 0.0" in client.get("/metrics").text

        auto_resp = client.post(
            "/v1/rank",
            json={"customer_id": 1001, "country": "United Kingdom", "candidate_stock_codes": ["SKU_1", "SKU_2"]},
        )
        assert auto_resp.status_code == 200
        assert auto_resp.json()["model_used"] == "popularity"
        assert auto_resp.json()["is_cold_start"] is False

        dcn_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 1001,
                "country": "United Kingdom",
                "candidate_stock_codes": ["SKU_1", "SKU_2"],
                "strategy": "dcn",
            },
        )
        assert dcn_resp.status_code == 200
        assert dcn_resp.json()["model_used"] == "dcn"
