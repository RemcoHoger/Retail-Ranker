"""Unmocked end-to-end integration test from raw parquet ingestion to FastAPI serving.

Exercises the complete contract across ``retail_ranker.data`` ->
``retail_ranker.features`` -> ``retail_ranker.training`` (with real MLflow run
logging and artifact persistence) -> ``retail_ranker.api.create_app`` -> HTTP
requests via ``TestClient``.
"""

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import mlflow
import polars as pl
import pytest

from configs.configs import APIConfig
from retail_ranker.api import create_app
from retail_ranker.data import (
    clean_object_columns,
    deduplicate_rows,
    delete_invalid_rows_and_unecessary_columns,
    filter_administrative_products,
    load_data,
    normalize_column_names,
)
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
    main as run_feature_pipeline,
)
from retail_ranker.models import (
    HISTORY_AGGREGATION_MEAN,
    MODEL_ARTIFACT_FILENAME,
    load_model_artifact,
)
from retail_ranker.training import (
    METRICS_ARTIFACT_FILENAME,
    PROMOTION_ARTIFACT_FILENAME,
    main as run_training_pipeline,
)


def _build_raw_transactions_parquet(path: Path) -> Path:
    """Write a raw Online Retail II-shaped Parquet file with noise, guests, and returning customers."""
    raw_df = pl.DataFrame(
        {
            "Invoice": [
                " 489001 ",
                "489001",  # exact duplicate after trimming
                "489001",
                "489002",
                "489003",
                "489004",
                "489005",
                "489006",
                "489007",
                "489008",
                "489008",
                "489009",  # anonymous guest in training window
                "C500000",  # cancellation (filtered out)
                "489010",  # administrative POST row (filtered out)
                "489011",  # test-split invoice for returning customer 1001
                "489012",  # test-split invoice for new customer 1004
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
                "SKU_1",
                "SKU_3",
                "SKU_4",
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
                "Item One",
                "Item Three",
                "Item Four",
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
            "Price": [5.0, 5.0, 3.5, 3.5, 4.0, 2.5, 6.0, 7.0, 5.0, 4.0, 2.5, 5.0, 5.0, 15.0, 3.5, 5.0],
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


def test_unmocked_offline_pipeline_to_fastapi_serving(tmp_path: Path):
    raw_parquet = _build_raw_transactions_parquet(tmp_path / "raw.parquet")

    # 1. Real data cleaning stage.
    df = load_data(raw_parquet)
    df = normalize_column_names(df)
    df = clean_object_columns(df)
    df = delete_invalid_rows_and_unecessary_columns(df)
    df = filter_administrative_products(df)
    cleaned_df = deduplicate_rows(df)
    assert cleaned_df.height == 13

    # 2. Real feature engineering stage.
    feature_outputs = run_feature_pipeline(
        df=cleaned_df,
        train_fraction=0.8,
        max_history_len=5,
        num_negatives=2,
        seed=42,
    )
    assert len(feature_outputs["mappings"]["item_to_idx"]) == 6
    assert not feature_outputs["test_ranking"].is_empty()

    # 3. Real training, evaluation, artifact persistence, and MLflow tracking.
    artifacts_dir = tmp_path / "models"
    mlflow_uri = (tmp_path / "mlruns").resolve().as_uri()
    previous_tracking_uri = mlflow.get_tracking_uri()
    try:
        train_result = run_training_pipeline(
            feature_outputs=feature_outputs,
            artifacts_dir=artifacts_dir,
            epochs=1,
            batch_size=8,
            context_dropout=0.1,
            max_history_len=5,
            eval_k=2,
            num_eval_negatives=3,
            seed=42,
            enable_mlflow=True,
            mlflow_experiment_name="e2e-pipeline-to-api",
            mlflow_tracking_uri=mlflow_uri,
        )

        for filename in (
            MODEL_ARTIFACT_FILENAME,
            METRICS_ARTIFACT_FILENAME,
            PROMOTION_ARTIFACT_FILENAME,
            POPULARITY_ARTIFACT_FILENAME,
            MAPPINGS_ARTIFACT_FILENAME,
            CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
        ):
            assert (artifacts_dir / filename).is_file(), f"Missing persisted artifact: {filename}"

        persisted_promotion = json.loads((artifacts_dir / PROMOTION_ARTIFACT_FILENAME).read_text(encoding="utf-8"))
        assert persisted_promotion == train_result["promotion"]
        assert persisted_promotion["champion_model"] in {"dcn", "popularity"}

        persisted_metrics = json.loads((artifacts_dir / METRICS_ARTIFACT_FILENAME).read_text(encoding="utf-8"))
        assert set(persisted_metrics.keys()) == {"dcn", "popularity"}
        for model_key in ("dcn", "popularity"):
            for metric_key in ("hit_rate_at_k", "ndcg_at_k"):
                value = persisted_metrics[model_key][metric_key]
                assert math.isfinite(value) and 0.0 <= value <= 1.0
        assert math.isfinite(persisted_metrics["dcn"]["bce_loss"]) and persisted_metrics["dcn"]["bce_loss"] >= 0.0

        run_id = train_result["mlflow_run_id"]
        assert run_id is not None
        mlflow_client = mlflow.tracking.MlflowClient(tracking_uri=mlflow_uri)
        parent_run = mlflow_client.get_run(run_id)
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
        assert parent_run.data.tags["champion_model"] == persisted_promotion["champion_model"]
        assert parent_run.data.tags["dcn_promoted"] == str(persisted_promotion["dcn_promoted"]).lower()

        child_runs = mlflow_client.search_runs(
            experiment_ids=[parent_run.info.experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{run_id}'",
        )
        child_names = {r.info.run_name: r for r in child_runs}
        assert set(child_names.keys()) == {"dcn-ranker", "popularity-baseline"}
        dcn_run = child_names["dcn-ranker"]
        assert dcn_run.data.params["context_dropout"] == "0.1"
        assert dcn_run.data.metrics["hit_rate_at_k"] == pytest.approx(persisted_metrics["dcn"]["hit_rate_at_k"])
        assert dcn_run.data.metrics["ndcg_at_k"] == pytest.approx(persisted_metrics["dcn"]["ndcg_at_k"])
        assert dcn_run.data.metrics["bce_loss"] == pytest.approx(persisted_metrics["dcn"]["bce_loss"])
        assert math.isfinite(dcn_run.data.metrics["train_loss"]) and dcn_run.data.metrics["train_loss"] >= 0.0
        assert MODEL_ARTIFACT_FILENAME in {a.path for a in mlflow_client.list_artifacts(dcn_run.info.run_id)}

        pop_run = child_names["popularity-baseline"]
        assert pop_run.data.metrics["hit_rate_at_k"] == pytest.approx(persisted_metrics["popularity"]["hit_rate_at_k"])
        assert pop_run.data.metrics["ndcg_at_k"] == pytest.approx(persisted_metrics["popularity"]["ndcg_at_k"])
        assert POPULARITY_ARTIFACT_FILENAME in {a.path for a in mlflow_client.list_artifacts(pop_run.info.run_id)}
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)

    # 4. Real FastAPI serving from the freshly trained bundle.
    app = create_app(config=APIConfig(artifacts_dir=str(artifacts_dir)))
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {"status": "ready"}

        # Auto mode routes returning customer according to promotion decision.
        auto_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 1001,
                "country": "United Kingdom",
                "month": 11,
                "candidate_stock_codes": ["SKU_1", "SKU_2", "SKU_6", "UNSEEN_SKU"],
            },
        )
        assert auto_resp.status_code == 200
        assert auto_resp.json()["model_used"] == persisted_promotion["champion_model"]
        assert auto_resp.json()["is_cold_start"] is False

        # Explicit strategy="dcn" routes returning customer 1001 to DCN and scores unseen SKU as 0.0.
        dcn_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 1001,
                "country": "United Kingdom",
                "month": 11,
                "candidate_stock_codes": ["SKU_1", "SKU_2", "SKU_6", "UNSEEN_SKU"],
                "strategy": "dcn",
            },
        )
        assert dcn_resp.status_code == 200
        dcn_body = dcn_resp.json()
        assert dcn_body["model_used"] == "dcn"
        assert dcn_body["is_cold_start"] is False
        assert dcn_body["num_unknown_candidates"] == 1
        assert [item["rank"] for item in dcn_body["items"]] == [1, 2, 3, 4]
        dcn_scores = [item["score"] for item in dcn_body["items"]]
        assert dcn_scores == sorted(dcn_scores, reverse=True)
        assert dcn_body["items"][-1] == {"stock_code": "UNSEEN_SKU", "score": 0.0, "rank": 4}
        assert all(0.0 < score < 1.0 for score in dcn_scores[:-1])

        # Missing country and month still serve cleanly in-distribution under strategy="dcn".
        missing_ctx_resp = client.post(
            "/v1/rank",
            json={"customer_id": 1001, "candidate_stock_codes": ["SKU_1", "SKU_2"], "strategy": "dcn"},
        )
        assert missing_ctx_resp.status_code == 200
        assert missing_ctx_resp.json()["model_used"] == "dcn"

        # Anonymous cold-start guest routes to PopularityRanker trained on cleaned orders.
        cold_resp = client.post(
            "/v1/rank",
            json={"country": "United Kingdom", "candidate_stock_codes": ["SKU_1", "SKU_2", "SKU_6"]},
        )
        assert cold_resp.status_code == 200
        cold_body = cold_resp.json()
        assert cold_body["model_used"] == "popularity"
        assert cold_body["is_cold_start"] is True
        assert cold_body["items"][0]["stock_code"] == "SKU_1"
        cold_scores = [item["score"] for item in cold_body["items"]]
        assert cold_scores == sorted(cold_scores, reverse=True)
        assert [item["rank"] for item in cold_body["items"]] == [1, 2, 3]

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "rank_requests_total" in metrics_resp.text
        assert "predicted_score_bucket" in metrics_resp.text


def test_unmocked_mean_pooling_pipeline_reload_and_serving(tmp_path: Path):
    raw_parquet = _build_raw_transactions_parquet(tmp_path / "raw_mean.parquet")

    df = load_data(raw_parquet)
    df = normalize_column_names(df)
    df = clean_object_columns(df)
    df = delete_invalid_rows_and_unecessary_columns(df)
    df = filter_administrative_products(df)
    cleaned_df = deduplicate_rows(df)

    feature_outputs = run_feature_pipeline(
        df=cleaned_df,
        train_fraction=0.8,
        max_history_len=5,
        num_negatives=2,
        seed=42,
    )

    artifacts_dir = tmp_path / "models_mean"
    run_training_pipeline(
        feature_outputs=feature_outputs,
        artifacts_dir=artifacts_dir,
        epochs=1,
        batch_size=8,
        max_history_len=5,
        history_aggregation=HISTORY_AGGREGATION_MEAN,
        eval_k=2,
        num_eval_negatives=3,
        seed=42,
        enable_mlflow=False,
    )

    reloaded = load_model_artifact(artifacts_dir / MODEL_ARTIFACT_FILENAME)
    assert reloaded.config.history_aggregation == HISTORY_AGGREGATION_MEAN

    app = create_app(config=APIConfig(artifacts_dir=str(artifacts_dir)))
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200

        returning_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 1001,
                "country": "United Kingdom",
                "month": 11,
                "candidate_stock_codes": ["SKU_1", "SKU_2", "SKU_6"],
                "strategy": "dcn",
            },
        )
        assert returning_resp.status_code == 200
        returning_body = returning_resp.json()
        assert returning_body["model_used"] == "dcn"
        assert returning_body["is_cold_start"] is False
        scores = [item["score"] for item in returning_body["items"]]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 < s < 1.0 for s in scores)

        cold_dcn_resp = client.post(
            "/v1/rank",
            json={
                "country": "United Kingdom",
                "candidate_stock_codes": ["SKU_1", "SKU_2"],
                "strategy": "dcn",
            },
        )
        assert cold_dcn_resp.status_code == 200
        cold_dcn_body = cold_dcn_resp.json()
        assert cold_dcn_body["model_used"] == "dcn"
        assert cold_dcn_body["is_cold_start"] is True
        assert all(0.0 < item["score"] < 1.0 for item in cold_dcn_body["items"])
