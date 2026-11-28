"""End-to-end integration tests for the FastAPI candidate-ranking service."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import polars as pl
import pytest
import torch

from configs.configs import APIConfig, PathsConfig
from retail_ranker.api import create_app
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    GLOBAL_COUNTRY_KEY,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from retail_ranker.models import (
    MODEL_ARTIFACT_FILENAME,
    DCNConfig,
    DCNRanker,
    save_model_artifact,
)


def _create_temp_bundle(bundle_dir: Path) -> Path:
    """Create a self-contained serving bundle on disk for isolated E2E tests."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    model = DCNRanker(
        DCNConfig(
            num_items=4,
            num_countries=2,
            item_emb_dim=8,
            country_emb_dim=4,
            month_emb_dim=2,
            num_cross_layers=1,
            mlp_hidden_dims=(8,),
            dropout=0.0,
        )
    )
    save_model_artifact(model, bundle_dir / MODEL_ARTIFACT_FILENAME)
    (bundle_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(
        json.dumps(
            {
                "item_to_idx": {"85123A": 1, "22423": 2, "85099B": 3, "47566": 4},
                "country_to_idx": {"United Kingdom": 1, "Germany": 2},
            }
        ),
        encoding="utf-8",
    )
    pl.DataFrame(
        {
            "country": ["United Kingdom", "United Kingdom", GLOBAL_COUNTRY_KEY, GLOBAL_COUNTRY_KEY],
            "stock_code": ["85123A", "22423", "22423", "85123A"],
            "popularity_score": [1.0, 0.7, 1.0, 0.8],
        }
    ).write_parquet(bundle_dir / POPULARITY_ARTIFACT_FILENAME)
    pl.DataFrame(
        {
            "customer_id": pl.Series([13085], dtype=pl.Int64),
            "history_item_indices": pl.Series([[1, 3]], dtype=pl.List(pl.Int64)),
        }
    ).write_parquet(bundle_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
    return bundle_dir


def test_end_to_end_api_serving_with_serialized_bundle(tmp_path: Path):
    bundle_dir = _create_temp_bundle(tmp_path / "models")
    app = create_app(config=APIConfig(artifacts_dir=str(bundle_dir)))

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        # Returning customer with missing month & unseen candidate still succeeds end-to-end.
        dcn_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 13085,
                "country": "United Kingdom",
                "candidate_stock_codes": ["85123A", "22423", "UNSEEN_999"],
            },
        )
        assert dcn_resp.status_code == 200
        dcn_payload = dcn_resp.json()
        assert dcn_payload["model_used"] == "dcn"
        assert dcn_payload["is_cold_start"] is False
        assert dcn_payload["num_unknown_candidates"] == 1
        assert [entry["rank"] for entry in dcn_payload["items"]] == [1, 2, 3]
        assert dcn_payload["items"][-1] == {"stock_code": "UNSEEN_999", "score": 0.0, "rank": 3}

        # Anonymous guest falls back to PopularityRanker.
        cold_resp = client.post(
            "/v1/rank",
            json={
                "country": "United Kingdom",
                "candidate_stock_codes": ["22423", "85123A"],
            },
        )
        assert cold_resp.status_code == 200
        cold_payload = cold_resp.json()
        assert cold_payload["model_used"] == "popularity"
        assert cold_payload["is_cold_start"] is True
        assert cold_payload["items"][0]["stock_code"] == "85123A"

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert 'rank_requests_total{is_cold_start="false",model_used="dcn"}' in metrics_resp.text
        assert 'rank_requests_total{is_cold_start="true",model_used="popularity"}' in metrics_resp.text
        assert 'predicted_score_bucket{le="0.5",model_used="dcn"}' in metrics_resp.text
        assert 'predicted_score_bucket{le="1.0",model_used="popularity"}' in metrics_resp.text


def test_end_to_end_api_serving_against_saved_project_models():
    models_dir = Path(PathsConfig.models_dir)
    if not (models_dir / MODEL_ARTIFACT_FILENAME).is_file():
        pytest.skip("Trained project artifacts are not present in models/")

    mappings = json.loads((models_dir / MAPPINGS_ARTIFACT_FILENAME).read_text(encoding="utf-8"))
    sample_candidates = list(mappings["item_to_idx"].keys())[:5]
    sample_country = next(iter(mappings["country_to_idx"].keys()))

    histories_df = pl.read_parquet(models_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
    returning_customer_id = int(
        histories_df.filter(pl.col("history_item_indices").list.eval(pl.element() > 0).list.any())
        .select("customer_id")
        .head(1)
        .item()
    )

    app = create_app(config=APIConfig(artifacts_dir=str(models_dir)))
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200

        returning_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": returning_customer_id,
                "country": sample_country,
                "candidate_stock_codes": sample_candidates,
                "top_k": 3,
            },
        )
        assert returning_resp.status_code == 200
        returning_data = returning_resp.json()
        assert returning_data["model_used"] == "dcn"
        assert returning_data["is_cold_start"] is False
        assert len(returning_data["items"]) == 3
        assert all(0.0 < item["score"] < 1.0 for item in returning_data["items"])

        cold_resp = client.post(
            "/v1/rank",
            json={"country": sample_country, "candidate_stock_codes": sample_candidates},
        )
        assert cold_resp.status_code == 200
        cold_data = cold_resp.json()
        assert cold_data["model_used"] == "popularity"
        assert cold_data["is_cold_start"] is True

        assert client.get("/metrics").status_code == 200
