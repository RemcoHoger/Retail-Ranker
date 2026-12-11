"""Unit tests for ``configs.configs.APIConfig`` and ``retail_ranker.api``."""

import json
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
import polars as pl
from prometheus_client.parser import text_string_to_metric_families
from pydantic import ValidationError
import pytest
import torch

from configs.configs import APIConfig, PathsConfig
from retail_ranker.api import create_app
from retail_ranker.api.schemas import RankRequest
from retail_ranker.api.serving import (
    CustomerHistoryStore,
    load_serving_bundle,
    rank_candidates,
)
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


def _write_serving_bundle(bundle_dir: Path) -> Path:
    """Persist a deterministic minimal serving bundle into ``bundle_dir``."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    config = DCNConfig(
        num_items=3,
        num_countries=2,
        item_emb_dim=4,
        country_emb_dim=2,
        month_emb_dim=2,
        num_cross_layers=1,
        mlp_hidden_dims=(4,),
        dropout=0.0,
    )
    model = DCNRanker(config)
    save_model_artifact(model, bundle_dir / MODEL_ARTIFACT_FILENAME)

    mappings = {
        "item_to_idx": {"SKU_A": 1, "SKU_B": 2, "SKU_C": 3},
        "country_to_idx": {"United Kingdom": 1, "France": 2},
    }
    (bundle_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(json.dumps(mappings), encoding="utf-8")

    popularity_df = pl.DataFrame(
        {
            "country": [
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
                "France",
                GLOBAL_COUNTRY_KEY,
                GLOBAL_COUNTRY_KEY,
                GLOBAL_COUNTRY_KEY,
            ],
            "stock_code": ["SKU_B", "SKU_A", "SKU_C", "SKU_C", "SKU_A", "SKU_B", "SKU_C"],
            "popularity_score": [1.0, 0.5, 0.2, 1.0, 1.0, 0.6, 0.3],
        }
    )
    popularity_df.write_parquet(bundle_dir / POPULARITY_ARTIFACT_FILENAME)

    histories_df = pl.DataFrame(
        {
            "customer_id": pl.Series([100, 200], dtype=pl.Int64),
            "history_item_indices": pl.Series([[1, 2], [0]], dtype=pl.List(pl.Int64)),
        }
    )
    histories_df.write_parquet(bundle_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
    return bundle_dir


# ---------------------------------------------------------------------------
# APIConfig.from_env
# ---------------------------------------------------------------------------


def test_api_config_from_env_defaults_overrides_and_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("MODELS_DIR", raising=False)
    monkeypatch.delenv("MAX_CANDIDATES", raising=False)
    monkeypatch.delenv("TORCH_NUM_THREADS", raising=False)
    default_cfg = APIConfig.from_env()
    assert default_cfg == APIConfig(artifacts_dir=PathsConfig.models_dir, max_candidates=500, torch_num_threads=None)

    monkeypatch.setenv("MODELS_DIR", f"  {tmp_path}  ")
    monkeypatch.setenv("MAX_CANDIDATES", "250")
    monkeypatch.setenv("TORCH_NUM_THREADS", "4")
    custom_cfg = APIConfig.from_env()
    assert custom_cfg == APIConfig(artifacts_dir=str(tmp_path), max_candidates=250, torch_num_threads=4)

    monkeypatch.setenv("MODELS_DIR", "   ")
    with pytest.raises(ValueError, match="MODELS_DIR cannot be empty"):
        APIConfig.from_env()
    monkeypatch.setenv("MODELS_DIR", "models")

    for bad_val in ("", "abc", "0", "-3"):
        monkeypatch.setenv("MAX_CANDIDATES", bad_val)
        with pytest.raises(ValueError, match="MAX_CANDIDATES"):
            APIConfig.from_env()
    monkeypatch.setenv("MAX_CANDIDATES", "500")

    for bad_val in ("", "xyz", "0", "-1"):
        monkeypatch.setenv("TORCH_NUM_THREADS", bad_val)
        with pytest.raises(ValueError, match="TORCH_NUM_THREADS"):
            APIConfig.from_env()


# ---------------------------------------------------------------------------
# RankRequest schema validation
# ---------------------------------------------------------------------------


def test_rank_request_validates_normalizes_and_rejects_invalid_inputs():
    req = RankRequest(
        candidate_stock_codes=["  SKU_A ", "SKU_B", "SKU_A", " SKU_C "],
        customer_id=100,
        country="  United Kingdom  ",
        month=11,
        top_k=2,
        strategy="dcn",
    )
    assert req.candidate_stock_codes == ["SKU_A", "SKU_B", "SKU_C"]
    assert req.country == "United Kingdom"
    assert req.month == 11
    assert req.top_k == 2
    assert req.strategy == "dcn"

    blank_country_req = RankRequest(candidate_stock_codes=["SKU_A"], country="   ")
    assert blank_country_req.country is None
    assert blank_country_req.month is None
    assert blank_country_req.strategy == "auto"

    explicit_none_country_req = RankRequest(candidate_stock_codes=["SKU_A"], country=None)
    assert explicit_none_country_req.country is None

    for bad_kwargs in (
        {"candidate_stock_codes": []},
        {"candidate_stock_codes": ["   "]},
        {"candidate_stock_codes": ["SKU_A"], "month": 0},
        {"candidate_stock_codes": ["SKU_A"], "month": 13},
        {"candidate_stock_codes": ["SKU_A"], "month": True},
        {"candidate_stock_codes": ["SKU_A"], "customer_id": True},
        {"candidate_stock_codes": ["SKU_A"], "customer_id": "100"},
        {"candidate_stock_codes": ["SKU_A"], "top_k": 0},
        {"candidate_stock_codes": ["SKU_A"], "top_k": False},
        {"candidate_stock_codes": ["SKU_A"], "strategy": "xgboost"},
        {"candidate_stock_codes": ["SKU_A"], "unexpected": 1},
    ):
        with pytest.raises(ValidationError):
            RankRequest(**bad_kwargs)


# ---------------------------------------------------------------------------
# Serving bundle loading & CustomerHistoryStore
# ---------------------------------------------------------------------------


def test_load_serving_bundle_and_history_store_validation(tmp_path: Path):
    bundle_dir = _write_serving_bundle(tmp_path / "valid")
    bundle = load_serving_bundle(bundle_dir)

    assert len(bundle.history_store) == 1
    assert bundle.history_store.get(100) == [1, 2]
    # Customer 200 only had [PAD_UNK_IDX], so they are treated as cold-start.
    assert bundle.history_store.get(200) is None
    assert bundle.history_store.get(None) is None
    assert bundle.history_store.get(9999) is None

    # Missing required artifact files fail clearly.
    for missing_name in (
        MODEL_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        POPULARITY_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    ):
        incomplete = _write_serving_bundle(tmp_path / f"missing_{missing_name}")
        (incomplete / missing_name).unlink()
        with pytest.raises(FileNotFoundError):
            load_serving_bundle(incomplete)

    # Out-of-bounds item mapping index vs model config is rejected.
    oob_item = _write_serving_bundle(tmp_path / "oob_item")
    (oob_item / MAPPINGS_ARTIFACT_FILENAME).write_text(
        json.dumps({"item_to_idx": {"SKU_A": 99}, "country_to_idx": {"United Kingdom": 1}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="item_to_idx max index"):
        load_serving_bundle(oob_item)

    # Out-of-bounds country mapping index vs model config is rejected.
    oob_country = _write_serving_bundle(tmp_path / "oob_country")
    (oob_country / MAPPINGS_ARTIFACT_FILENAME).write_text(
        json.dumps({"item_to_idx": {"SKU_A": 1}, "country_to_idx": {"United Kingdom": 99}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="country_to_idx max index"):
        load_serving_bundle(oob_country)

    # Out-of-bounds or null history entries are rejected.
    oob_hist_path = tmp_path / "oob_hist.parquet"
    pl.DataFrame(
        {
            "customer_id": pl.Series([1], dtype=pl.Int64),
            "history_item_indices": pl.Series([[99]], dtype=pl.List(pl.Int64)),
        }
    ).write_parquet(oob_hist_path)
    with pytest.raises(ValueError, match="outside valid range"):
        CustomerHistoryStore.from_parquet(oob_hist_path, max_item_idx=3)

    null_hist_path = tmp_path / "null_hist.parquet"
    pl.DataFrame(
        {
            "customer_id": pl.Series([1], dtype=pl.Int64),
            "history_item_indices": pl.Series([[None]], dtype=pl.List(pl.Int64)),
        }
    ).write_parquet(null_hist_path)
    with pytest.raises(ValueError, match="null item index"):
        CustomerHistoryStore.from_parquet(null_hist_path, max_item_idx=3)

    null_cid_path = tmp_path / "null_cid.parquet"
    pl.DataFrame(
        {
            "customer_id": pl.Series([None], dtype=pl.Int64),
            "history_item_indices": pl.Series([[1]], dtype=pl.List(pl.Int64)),
        }
    ).write_parquet(null_cid_path)
    with pytest.raises(ValueError, match="null customer_id"):
        CustomerHistoryStore.from_parquet(null_cid_path, max_item_idx=3)

    # Non-integer customer_id dtypes (bool/float/str) are rejected.
    for idx, bad_cid_series in enumerate(
        (
            pl.Series("customer_id", [True], dtype=pl.Boolean),
            pl.Series("customer_id", [100.5], dtype=pl.Float64),
            pl.Series("customer_id", ["100"], dtype=pl.Utf8),
        )
    ):
        bad_cid_path = tmp_path / f"bad_cid_dtype_{idx}.parquet"
        pl.DataFrame(
            {
                "customer_id": bad_cid_series,
                "history_item_indices": pl.Series([[1]], dtype=pl.List(pl.Int64)),
            }
        ).write_parquet(bad_cid_path)
        with pytest.raises(TypeError, match='Column "customer_id" must have an integer dtype'):
            CustomerHistoryStore.from_parquet(bad_cid_path, max_item_idx=3)

    # Non-List-of-integer history_item_indices dtypes are rejected.
    for idx, bad_hist_series in enumerate(
        (
            pl.Series("history_item_indices", [[True]], dtype=pl.List(pl.Boolean)),
            pl.Series("history_item_indices", [[1.5]], dtype=pl.List(pl.Float64)),
            pl.Series("history_item_indices", [["1"]], dtype=pl.List(pl.Utf8)),
            pl.Series("history_item_indices", [1], dtype=pl.Int64),
        )
    ):
        bad_hist_path = tmp_path / f"bad_hist_dtype_{idx}.parquet"
        pl.DataFrame(
            {
                "customer_id": pl.Series([1], dtype=pl.Int64),
                "history_item_indices": bad_hist_series,
            }
        ).write_parquet(bad_hist_path)
        with pytest.raises(TypeError, match='Column "history_item_indices" must have a List of integer dtype'):
            CustomerHistoryStore.from_parquet(bad_hist_path, max_item_idx=3)


# ---------------------------------------------------------------------------
# Pure Python ranking, cold-start routing & edge cases
# ---------------------------------------------------------------------------


def test_rank_candidates_routing_cold_start_oov_and_top_k(tmp_path: Path):
    bundle = load_serving_bundle(_write_serving_bundle(tmp_path / "bundle"))

    # Returning customer under "auto" routes to DCN and tracks unknown candidates.
    returning_res = rank_candidates(
        bundle,
        ["SKU_A", "SKU_B", "SKU_UNSEEN"],
        customer_id=100,
        country="United Kingdom",
        month=11,
    )
    assert returning_res.model_used == "dcn"
    assert returning_res.is_cold_start is False
    assert returning_res.num_candidates == 3
    assert returning_res.num_unknown_candidates == 1
    assert len(returning_res.ranked_items) == 3
    scores = [score for _, score in returning_res.ranked_items]
    assert scores == sorted(scores, reverse=True)
    assert returning_res.ranked_items[-1] == ("SKU_UNSEEN", 0.0)
    assert all(0.0 < s < 1.0 for _, s in returning_res.ranked_items[:-1])

    # All-unknown candidates under DCN return deterministic 0.0 scores without invoking the network.
    all_unknown_res = rank_candidates(
        bundle,
        ["UNSEEN_1", "UNSEEN_2"],
        customer_id=100,
        strategy="dcn",
    )
    assert all_unknown_res.model_used == "dcn"
    assert all_unknown_res.num_unknown_candidates == 2
    assert all_unknown_res.ranked_items == [("UNSEEN_1", 0.0), ("UNSEEN_2", 0.0)]

    # Anonymous / unseen / [0]-only customer under "auto" falls back to PopularityRanker.
    for cold_cid in (None, 9999, 200):
        cold_res = rank_candidates(
            bundle,
            ["SKU_A", "SKU_B", "SKU_UNSEEN"],
            customer_id=cold_cid,
            country="United Kingdom",
        )
        assert cold_res.model_used == "popularity"
        assert cold_res.is_cold_start is True
        assert cold_res.num_unknown_candidates == 1
        assert cold_res.ranked_items == [("SKU_B", 1.0), ("SKU_A", 0.5), ("SKU_UNSEEN", 0.0)]

    # Unseen / Unspecified / None country falls back to __GLOBAL__ popularity table.
    global_res = rank_candidates(bundle, ["SKU_B", "SKU_A"], customer_id=None, country="Mars")
    assert global_res.ranked_items == [("SKU_A", 1.0), ("SKU_B", 0.6)]

    # Explicit strategy overrides work in both directions.
    forced_dcn = rank_candidates(bundle, ["SKU_A"], customer_id=None, country=None, month=None, strategy="dcn")
    assert forced_dcn.model_used == "dcn"
    assert forced_dcn.is_cold_start is True
    # Single-candidate N=1 returns a 1-element list cleanly (verifies squeeze(0) handling).
    assert len(forced_dcn.ranked_items) == 1 and 0.0 < forced_dcn.ranked_items[0][1] < 1.0

    forced_pop = rank_candidates(
        bundle, ["SKU_A", "SKU_B", "SKU_C"], customer_id=100, country="United Kingdom", top_k=2, strategy="popularity"
    )
    assert forced_pop.model_used == "popularity"
    assert forced_pop.is_cold_start is False
    assert forced_pop.ranked_items == [("SKU_B", 1.0), ("SKU_A", 0.5)]


def test_rank_candidates_truncates_history_longer_than_max_history_len(tmp_path: Path):
    bundle_dir = _write_serving_bundle(tmp_path / "truncation_bundle")
    pl.DataFrame(
        {
            "customer_id": pl.Series([300, 301], dtype=pl.Int64),
            # Customer 300 has 4 items whose most-recent tail of length 2 matches customer 301 ([3, 2]).
            "history_item_indices": pl.Series([[1, 1, 3, 2], [3, 2]], dtype=pl.List(pl.Int64)),
        }
    ).write_parquet(bundle_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)

    bundle = load_serving_bundle(bundle_dir, max_history_len=2)
    res_long = rank_candidates(bundle, ["SKU_A", "SKU_B", "SKU_C"], customer_id=300, country="United Kingdom", month=6)
    res_tail = rank_candidates(bundle, ["SKU_A", "SKU_B", "SKU_C"], customer_id=301, country="United Kingdom", month=6)

    assert res_long.model_used == "dcn"
    assert res_tail.model_used == "dcn"
    assert [code for code, _ in res_long.ranked_items] == [code for code, _ in res_tail.ranked_items]
    for (_, s_long), (_, s_tail) in zip(res_long.ranked_items, res_tail.ranked_items, strict=True):
        assert s_long == pytest.approx(s_tail, abs=1e-6)


# ---------------------------------------------------------------------------
# FastAPI routes, readiness, error codes & Prometheus metrics
# ---------------------------------------------------------------------------


def _get_prometheus_sample(
    metrics_text: str,
    sample_name: str,
    *,
    default: float | None = None,
    **expected_labels: str,
) -> float:
    """Parse public ``/metrics`` text and return the value of a matching Prometheus sample."""
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name == sample_name and sample.labels == expected_labels:
                return float(sample.value)
    if default is not None:
        return default
    raise AssertionError(f"Metric sample {sample_name}{expected_labels} not found in /metrics output")


def test_api_endpoints_readiness_validation_and_prometheus_metrics(tmp_path: Path):
    bundle_dir = _write_serving_bundle(tmp_path / "api_bundle")

    # Unwarmed app reports live on /health but 503 on /ready and /v1/rank.
    unloaded_app = create_app(config=APIConfig(artifacts_dir=str(bundle_dir)), warm_cache=False)
    with TestClient(unloaded_app) as unloaded_client:
        assert unloaded_client.get("/health").json() == {"status": "ok"}
        assert unloaded_client.get("/ready").status_code == 503
        assert unloaded_client.post("/v1/rank", json={"candidate_stock_codes": ["SKU_A"]}).status_code == 503

    # Warmed app enforces torch_num_threads, max_candidates, and records Prometheus metrics.
    cfg = APIConfig(artifacts_dir=str(bundle_dir), max_candidates=3, torch_num_threads=2)
    with mock.patch("retail_ranker.api.app.torch.set_num_threads") as mock_threads:
        app = create_app(config=cfg, warm_cache=True)
        with TestClient(app) as client:
            mock_threads.assert_called_once_with(2)
            assert client.get("/health").status_code == 200
            assert client.get("/ready").json() == {"status": "ready"}

            initial_metrics = client.get("/metrics").text
            for model_used in ("dcn", "popularity"):
                for is_cold_start in ("true", "false"):
                    assert (
                        f'rank_requests_total{{is_cold_start="{is_cold_start}",model_used="{model_used}"}}'
                        in initial_metrics
                    )
            for candidate_status in ("known", "unknown"):
                assert f'rank_candidates_total{{status="{candidate_status}"}}' in initial_metrics

            known_before = _get_prometheus_sample(initial_metrics, "rank_candidates_total", status="known")
            unknown_before = _get_prometheus_sample(initial_metrics, "rank_candidates_total", status="unknown")

            dcn_before = _get_prometheus_sample(
                initial_metrics, "rank_requests_total", model_used="dcn", is_cold_start="false"
            )
            pop_before = _get_prometheus_sample(
                initial_metrics, "rank_requests_total", model_used="popularity", is_cold_start="true"
            )
            dcn_hist_before = _get_prometheus_sample(
                initial_metrics, "predicted_score_sum", default=0.0, model_used="dcn"
            )
            dcn_hist_count_before = _get_prometheus_sample(
                initial_metrics, "predicted_score_count", default=0.0, model_used="dcn"
            )

            # Returning customer -> DCN
            resp_dcn = client.post(
                "/v1/rank",
                json={
                    "customer_id": 100,
                    "country": "United Kingdom",
                    "month": 11,
                    "candidate_stock_codes": ["SKU_A", "SKU_B", "SKU_UNSEEN"],
                },
            )
            assert resp_dcn.status_code == 200
            dcn_body = resp_dcn.json()
            assert dcn_body["model_used"] == "dcn"
            assert dcn_body["is_cold_start"] is False
            assert dcn_body["num_candidates"] == 3
            assert dcn_body["num_unknown_candidates"] == 1
            assert [item["rank"] for item in dcn_body["items"]] == [1, 2, 3]
            assert dcn_body["latency_ms"] >= 0.0

            # Cold-start customer without month -> Popularity fallback
            resp_pop = client.post(
                "/v1/rank",
                json={"country": "United Kingdom", "candidate_stock_codes": ["SKU_A", "SKU_B"], "top_k": 1},
            )
            assert resp_pop.status_code == 200
            pop_body = resp_pop.json()
            assert pop_body["model_used"] == "popularity"
            assert pop_body["is_cold_start"] is True
            assert pop_body["items"] == [{"stock_code": "SKU_B", "score": 1.0, "rank": 1}]

            # Exceeding max_candidates returns 422; invalid schema returns 422.
            too_many = client.post(
                "/v1/rank",
                json={"candidate_stock_codes": ["SKU_A", "SKU_B", "SKU_C", "SKU_D"]},
            )
            assert too_many.status_code == 422
            bad_month = client.post(
                "/v1/rank",
                json={"candidate_stock_codes": ["SKU_A"], "month": 13},
            )
            assert bad_month.status_code == 422

            # Custom and standard Prometheus metrics are exposed on /metrics and reflect exact deltas.
            metrics_resp = client.get("/metrics")
            assert metrics_resp.status_code == 200
            metrics_text = metrics_resp.text
            assert "rank_requests_total" in metrics_text
            assert "predicted_score_bucket" in metrics_text
            assert "http_request_duration_seconds" in metrics_text
            assert (
                _get_prometheus_sample(metrics_text, "rank_requests_total", model_used="dcn", is_cold_start="false")
                == dcn_before + 1.0
            )
            assert (
                _get_prometheus_sample(
                    metrics_text, "rank_requests_total", model_used="popularity", is_cold_start="true"
                )
                == pop_before + 1.0
            )
            assert _get_prometheus_sample(
                metrics_text, "predicted_score_count", model_used="dcn"
            ) == dcn_hist_count_before + len(dcn_body["items"])
            expected_dcn_score_sum = dcn_hist_before + sum(item["score"] for item in dcn_body["items"])
            assert _get_prometheus_sample(metrics_text, "predicted_score_sum", model_used="dcn") == pytest.approx(
                expected_dcn_score_sum
            )
            assert _get_prometheus_sample(metrics_text, "rank_candidates_total", status="known") == known_before + 4.0
            assert (
                _get_prometheus_sample(metrics_text, "rank_candidates_total", status="unknown") == unknown_before + 1.0
            )
            assert _get_prometheus_sample(metrics_text, "serving_dcn_promoted") == 1.0


def test_serving_promotion_gate_routes_auto_to_popularity_and_exposes_gauge(tmp_path: Path):
    bundle_dir = _write_serving_bundle(tmp_path / "demoted_bundle")
    promotion_path = bundle_dir / "promotion.json"

    # Malformed or non-boolean promotion.json fails fast.
    promotion_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON in promotion artifact"):
        load_serving_bundle(bundle_dir)

    promotion_path.write_text(json.dumps({"dcn_promoted": "false"}), encoding="utf-8")
    with pytest.raises(ValueError, match="boolean 'dcn_promoted'"):
        load_serving_bundle(bundle_dir)

    # Valid demotion switches auto mode for returning customers to Popularity and sets gauge=0.0.
    promotion_path.write_text(json.dumps({"champion_model": "popularity", "dcn_promoted": False}), encoding="utf-8")
    bundle = load_serving_bundle(bundle_dir)
    assert bundle.dcn_promoted is False

    auto_demoted = rank_candidates(
        bundle,
        ["SKU_A", "SKU_B"],
        customer_id=100,
        country="United Kingdom",
    )
    assert auto_demoted.model_used == "popularity"
    assert auto_demoted.is_cold_start is False

    forced_dcn = rank_candidates(
        bundle,
        ["SKU_A", "SKU_B"],
        customer_id=100,
        country="United Kingdom",
        strategy="dcn",
    )
    assert forced_dcn.model_used == "dcn"

    app = create_app(config=APIConfig(artifacts_dir=str(bundle_dir)))
    with TestClient(app) as client:
        resp = client.post(
            "/v1/rank",
            json={"customer_id": 100, "country": "United Kingdom", "candidate_stock_codes": ["SKU_A", "SKU_B"]},
        )
        assert resp.status_code == 200
        assert resp.json()["model_used"] == "popularity"
        assert resp.json()["is_cold_start"] is False
        assert _get_prometheus_sample(client.get("/metrics").text, "serving_dcn_promoted") == 0.0
