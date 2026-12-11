"""End-to-end integration tests for the FastAPI candidate-ranking service."""

import json
from pathlib import Path
import pickle

from fastapi.testclient import TestClient
import polars as pl
import pytest
import torch

from configs.configs import APIConfig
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
from scripts.generate_synthetic_models import generate_synthetic_serving_bundle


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
        assert 'rank_candidates_total{status="known"}' in metrics_resp.text
        assert 'rank_candidates_total{status="unknown"}' in metrics_resp.text
        assert 'predicted_score_bucket{le="0.5",model_used="dcn"}' in metrics_resp.text
        assert 'predicted_score_bucket{le="1.0",model_used="popularity"}' in metrics_resp.text


def test_end_to_end_api_serving_with_synthetic_bundle_ordering_and_determinism(tmp_path: Path):
    models_dir = generate_synthetic_serving_bundle(tmp_path / "models", seed=42)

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

        returning_payload = {
            "customer_id": returning_customer_id,
            "country": sample_country,
            "candidate_stock_codes": sample_candidates,
            "top_k": 3,
        }
        returning_resp = client.post("/v1/rank", json=returning_payload)
        assert returning_resp.status_code == 200
        returning_data = returning_resp.json()
        assert returning_data["model_used"] == "dcn"
        assert returning_data["is_cold_start"] is False
        assert len(returning_data["items"]) == 3
        assert [item["rank"] for item in returning_data["items"]] == [1, 2, 3]
        dcn_scores = [item["score"] for item in returning_data["items"]]
        assert all(0.0 < score < 1.0 for score in dcn_scores)
        assert dcn_scores == sorted(dcn_scores, reverse=True)

        # Identical requests against the same bundle must produce bit-identical deterministic rankings.
        repeat_resp = client.post("/v1/rank", json=returning_payload)
        assert repeat_resp.status_code == 200
        repeat_data = repeat_resp.json()
        assert repeat_data["items"] == returning_data["items"]
        assert repeat_data["model_used"] == returning_data["model_used"]
        assert repeat_data["is_cold_start"] == returning_data["is_cold_start"]
        assert repeat_data["num_unknown_candidates"] == returning_data["num_unknown_candidates"]

        cold_resp = client.post(
            "/v1/rank",
            json={"country": sample_country, "candidate_stock_codes": sample_candidates},
        )
        assert cold_resp.status_code == 200
        cold_data = cold_resp.json()
        assert cold_data["model_used"] == "popularity"
        assert cold_data["is_cold_start"] is True
        cold_scores = [item["score"] for item in cold_data["items"]]
        assert cold_scores == sorted(cold_scores, reverse=True)
        assert [item["rank"] for item in cold_data["items"]] == list(range(1, len(sample_candidates) + 1))

        assert client.get("/metrics").status_code == 200


def test_create_app_warm_cache_fails_fast_on_corrupt_or_mismatched_artifacts(tmp_path: Path):
    # Corrupt PyTorch checkpoint bytes fail lifespan startup immediately.
    corrupt_dir = _create_temp_bundle(tmp_path / "corrupt_checkpoint")
    (corrupt_dir / MODEL_ARTIFACT_FILENAME).write_bytes(b"not-a-valid-pytorch-checkpoint")
    corrupt_app = create_app(config=APIConfig(artifacts_dir=str(corrupt_dir)), warm_cache=True)
    with pytest.raises((RuntimeError, ValueError, pickle.UnpicklingError)):
        with TestClient(corrupt_app):
            pass

    # Mismatched item index exceeding model config.num_items fails lifespan startup.
    mismatch_dir = _create_temp_bundle(tmp_path / "mismatched_mappings")
    (mismatch_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(
        json.dumps(
            {
                "item_to_idx": {"85123A": 99},
                "country_to_idx": {"United Kingdom": 1},
            }
        ),
        encoding="utf-8",
    )
    mismatch_app = create_app(config=APIConfig(artifacts_dir=str(mismatch_dir)), warm_cache=True)
    with pytest.raises(ValueError, match="item_to_idx max index"):
        with TestClient(mismatch_app):
            pass

    # Missing required artifact file fails lifespan startup.
    missing_dir = _create_temp_bundle(tmp_path / "missing_popularity")
    (missing_dir / POPULARITY_ARTIFACT_FILENAME).unlink()
    missing_app = create_app(config=APIConfig(artifacts_dir=str(missing_dir)), warm_cache=True)
    with pytest.raises(FileNotFoundError, match="Popularity artifact not found"):
        with TestClient(missing_app):
            pass


def test_api_serving_strategy_overrides_all_oov_and_unspecified_country(tmp_path: Path):
    bundle_dir = _create_temp_bundle(tmp_path / "edge_cases")
    app = create_app(config=APIConfig(artifacts_dir=str(bundle_dir)))

    with TestClient(app) as client:
        # Explicit strategy="dcn" on cold-start customer serves finite DCN scores with is_cold_start=True.
        cold_dcn_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 999999,
                "country": "United Kingdom",
                "month": 10,
                "candidate_stock_codes": ["85123A", "22423"],
                "strategy": "dcn",
            },
        )
        assert cold_dcn_resp.status_code == 200
        cold_dcn_body = cold_dcn_resp.json()
        assert cold_dcn_body["model_used"] == "dcn"
        assert cold_dcn_body["is_cold_start"] is True
        assert all(0.0 < item["score"] < 1.0 for item in cold_dcn_body["items"])

        # Explicit strategy="popularity" on returning customer uses UK popularity while reporting is_cold_start=False.
        returning_pop_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 13085,
                "country": "United Kingdom",
                "candidate_stock_codes": ["22423", "85123A"],
                "strategy": "popularity",
            },
        )
        assert returning_pop_resp.status_code == 200
        returning_pop_body = returning_pop_resp.json()
        assert returning_pop_body["model_used"] == "popularity"
        assert returning_pop_body["is_cold_start"] is False
        assert [item["stock_code"] for item in returning_pop_body["items"]] == ["85123A", "22423"]

        # All-OOV candidates return 0.0 scores for both DCN and Popularity without crashing.
        for req_payload, expected_model in (
            ({"customer_id": 13085, "candidate_stock_codes": ["OOV_1", "OOV_2"]}, "dcn"),
            ({"country": "United Kingdom", "candidate_stock_codes": ["OOV_1", "OOV_2"]}, "popularity"),
        ):
            oov_resp = client.post("/v1/rank", json=req_payload)
            assert oov_resp.status_code == 200
            oov_body = oov_resp.json()
            assert oov_body["model_used"] == expected_model
            assert oov_body["num_unknown_candidates"] == 2
            assert oov_body["items"] == [
                {"stock_code": "OOV_1", "score": 0.0, "rank": 1},
                {"stock_code": "OOV_2", "score": 0.0, "rank": 2},
            ]

        # country="Unspecified" falls back to __GLOBAL__ popularity (22423 > 85123A) and serves cleanly in DCN.
        unspec_pop_resp = client.post(
            "/v1/rank",
            json={"country": "Unspecified", "candidate_stock_codes": ["85123A", "22423"]},
        )
        assert unspec_pop_resp.status_code == 200
        unspec_pop_body = unspec_pop_resp.json()
        assert unspec_pop_body["model_used"] == "popularity"
        assert [item["stock_code"] for item in unspec_pop_body["items"]] == ["22423", "85123A"]

        unspec_dcn_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": 13085,
                "country": "Unspecified",
                "candidate_stock_codes": ["85123A", "22423"],
            },
        )
        assert unspec_dcn_resp.status_code == 200
        assert unspec_dcn_resp.json()["model_used"] == "dcn"
