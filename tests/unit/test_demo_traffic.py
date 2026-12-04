"""Unit tests for ``scripts/demo_traffic.py``.

Verifies weighted catalog loading, Online Retail II-aligned synthetic payload
generation, weighted sampling fallback, readiness checks, paced traffic execution,
alert-trigger setting resolution, summary formatting, and CLI exit codes.
"""

from collections import Counter
import json
import math
from pathlib import Path
import random

import httpx
import polars as pl
import pytest

from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    GLOBAL_COUNTRY_KEY,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from scripts.demo_traffic import (
    ALERT_DEMO_COLD_START_RATIO,
    ALERT_DEMO_MAX_CANDIDATES,
    ALERT_DEMO_MIN_CANDIDATES,
    ALERT_DEMO_OOV_ITEM_PROBABILITY,
    ALERT_DEMO_REQUESTS_PER_SECOND,
    ALERTMANAGER_URL,
    DEFAULT_API_URL,
    DEFAULT_COLD_START_RATIO,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MIN_CANDIDATES,
    DEFAULT_OOV_ITEM_PROBABILITY,
    DEFAULT_REQUESTS_PER_SECOND,
    GRAFANA_DASHBOARD_URL,
    MIN_ITEM_WEIGHT,
    PROMETHEUS_ALERTS_URL,
    SYNTHETIC_OOV_SKU_PREFIX,
    DemoCatalog,
    DemoSummary,
    _sample_weighted_without_replacement,
    build_parser,
    build_random_rank_payload,
    check_api_ready,
    format_summary,
    load_demo_catalog,
    main,
    resolve_demo_settings,
    run_demo_traffic,
)


def _write_test_artifacts(
    models_dir: Path,
    *,
    items: dict[str, int] | None = None,
    countries: dict[str, int] | None = None,
    histories: list[tuple[int, list[int]]] | None = None,
    popularity_rows: list[dict] | None = None,
    write_popularity: bool = True,
) -> Path:
    """Create minimal mappings, customer history, and popularity artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    resolved_items = {"SKU_1": 1, "SKU_2": 2, "SKU_3": 3} if items is None else items
    resolved_countries = {"United Kingdom": 1, "France": 2, "NowhereLand": 3} if countries is None else countries
    resolved_histories = [(1001, [1, 2, 3]), (1002, [0, 0]), (1003, [3])] if histories is None else histories

    (models_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(
        json.dumps({"item_to_idx": resolved_items, "country_to_idx": resolved_countries}),
        encoding="utf-8",
    )
    pl.DataFrame(
        {
            "customer_id": pl.Series([cid for cid, _ in resolved_histories], dtype=pl.Int64),
            "history_item_indices": pl.Series([hist for _, hist in resolved_histories], dtype=pl.List(pl.Int64)),
        }
    ).write_parquet(models_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)

    if write_popularity:
        resolved_pop = (
            [
                {"country": GLOBAL_COUNTRY_KEY, "stock_code": "SKU_1", "popularity_score": 0.9},
                {"country": GLOBAL_COUNTRY_KEY, "stock_code": "SKU_2", "popularity_score": 0.01},
                {"country": "United Kingdom", "stock_code": "SKU_3", "popularity_score": 1.0},
            ]
            if popularity_rows is None
            else popularity_rows
        )
        pl.DataFrame(resolved_pop).write_parquet(models_dir / POPULARITY_ARTIFACT_FILENAME)
    return models_dir


class _FakeClock:
    """Deterministic monotonic clock advanced explicitly and on sleep calls."""

    def __init__(self, initial: float = 0.0, step_on_call: float = 0.0) -> None:
        self.now = initial
        self.step_on_call = step_on_call
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        current = self.now
        self.now += self.step_on_call
        return current

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_load_demo_catalog_loads_weighted_customers_countries_and_items(tmp_path: Path):
    models_dir = _write_test_artifacts(tmp_path / "models")

    catalog = load_demo_catalog(models_dir)

    assert catalog.customer_ids == (1001, 1003)
    assert catalog.customer_weights == (3.0, 1.0)
    assert catalog.countries == ("United Kingdom", "France", "NowhereLand")
    assert catalog.country_weights == pytest.approx((0.9194, 0.0134, 0.015))
    assert catalog.stock_codes == ("SKU_1", "SKU_2", "SKU_3")
    assert catalog.item_weights == (0.9, MIN_ITEM_WEIGHT, MIN_ITEM_WEIGHT)

    disjoint_dir = _write_test_artifacts(
        tmp_path / "disjoint_countries",
        countries={"Atlantis": 1, "ElDorado": 2},
    )
    disjoint_catalog = load_demo_catalog(disjoint_dir)
    assert disjoint_catalog.country_weights == (1.0, 1.0)


def test_load_demo_catalog_rejects_invalid_and_incomplete_artifacts(tmp_path: Path):
    for blank_dir in ("", "   ", Path("   ")):
        with pytest.raises(ValueError, match="models_dir must not be empty"):
            load_demo_catalog(blank_dir)

    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Missing mappings artifact"):
        load_demo_catalog(missing_dir)

    no_histories_dir = tmp_path / "no_histories"
    no_histories_dir.mkdir()
    (no_histories_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(
        json.dumps({"item_to_idx": {"A": 1}, "country_to_idx": {"France": 1}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing customer histories artifact"):
        load_demo_catalog(no_histories_dir)

    no_pop_dir = _write_test_artifacts(tmp_path / "no_pop", write_popularity=False)
    with pytest.raises(FileNotFoundError, match="Missing popularity artifact"):
        load_demo_catalog(no_pop_dir)

    empty_items_dir = _write_test_artifacts(tmp_path / "empty_items", items={})
    with pytest.raises(ValueError, match="No stock codes found"):
        load_demo_catalog(empty_items_dir)

    empty_countries_dir = _write_test_artifacts(tmp_path / "empty_countries", countries={})
    with pytest.raises(ValueError, match="No countries found"):
        load_demo_catalog(empty_countries_dir)

    no_returning_dir = _write_test_artifacts(tmp_path / "no_returning", histories=[(1001, [0, 0])])
    with pytest.raises(ValueError, match="No returning customers"):
        load_demo_catalog(no_returning_dir)

    # Malformed mappings.json (non-dict or missing keys).
    for idx, bad_mappings_payload in enumerate(
        (["not-a-dict"], {"item_to_idx": {"A": 1}}, {"item_to_idx": [], "country_to_idx": {}})
    ):
        bad_map_dir = _write_test_artifacts(tmp_path / f"bad_map_{idx}")
        (bad_map_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(json.dumps(bad_mappings_payload), encoding="utf-8")
        with pytest.raises(ValueError, match="Malformed mappings artifact"):
            load_demo_catalog(bad_map_dir)

    # Missing required columns in customer_histories.parquet.
    bad_hist_cols_dir = _write_test_artifacts(tmp_path / "bad_hist_cols")
    pl.DataFrame({"customer_id": [1]}).write_parquet(bad_hist_cols_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
    with pytest.raises(ValueError, match="Malformed customer histories artifact"):
        load_demo_catalog(bad_hist_cols_dir)

    # Null customer_id on a returning row in customer_histories.parquet.
    null_cid_dir = _write_test_artifacts(tmp_path / "null_cid")
    pl.DataFrame(
        {
            "customer_id": pl.Series([None], dtype=pl.Int64),
            "history_item_indices": pl.Series([[1, 2]], dtype=pl.List(pl.Int64)),
        }
    ).write_parquet(null_cid_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
    with pytest.raises(ValueError, match="Null customer_id found"):
        load_demo_catalog(null_cid_dir)

    # Missing required columns in popularity.parquet.
    bad_pop_cols_dir = _write_test_artifacts(tmp_path / "bad_pop_cols")
    pl.DataFrame({"country": [GLOBAL_COUNTRY_KEY]}).write_parquet(bad_pop_cols_dir / POPULARITY_ARTIFACT_FILENAME)
    with pytest.raises(ValueError, match="Malformed popularity artifact"):
        load_demo_catalog(bad_pop_cols_dir)

    # Corrupt Parquet bytes in customer_histories.parquet and popularity.parquet.
    corrupt_hist_dir = _write_test_artifacts(tmp_path / "corrupt_hist")
    (corrupt_hist_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME).write_bytes(b"not-parquet")
    with pytest.raises(ValueError, match="Corrupt customer histories artifact"):
        load_demo_catalog(corrupt_hist_dir)

    corrupt_pop_dir = _write_test_artifacts(tmp_path / "corrupt_pop")
    (corrupt_pop_dir / POPULARITY_ARTIFACT_FILENAME).write_bytes(b"not-parquet")
    with pytest.raises(ValueError, match="Corrupt popularity artifact"):
        load_demo_catalog(corrupt_pop_dir)

    # Non-integer customer_id dtypes (bool/float/str) in customer_histories.parquet.
    for idx, bad_cid_series in enumerate(
        (
            pl.Series("customer_id", [True], dtype=pl.Boolean),
            pl.Series("customer_id", [100.0], dtype=pl.Float64),
            pl.Series("customer_id", ["100"], dtype=pl.Utf8),
        )
    ):
        bad_cid_dir = _write_test_artifacts(tmp_path / f"bad_cid_dtype_{idx}")
        pl.DataFrame(
            {
                "customer_id": bad_cid_series,
                "history_item_indices": pl.Series([[1]], dtype=pl.List(pl.Int64)),
            }
        ).write_parquet(bad_cid_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
        with pytest.raises(ValueError, match="customer_id must be integer"):
            load_demo_catalog(bad_cid_dir)

    # Non-List-of-integer history_item_indices dtypes in customer_histories.parquet.
    for idx, bad_hist_series in enumerate(
        (
            pl.Series("history_item_indices", [1], dtype=pl.Int64),
            pl.Series("history_item_indices", [[True]], dtype=pl.List(pl.Boolean)),
            pl.Series("history_item_indices", [["1"]], dtype=pl.List(pl.Utf8)),
        )
    ):
        bad_hist_dir = _write_test_artifacts(tmp_path / f"bad_hist_dtype_{idx}")
        pl.DataFrame(
            {
                "customer_id": pl.Series([1], dtype=pl.Int64),
                "history_item_indices": bad_hist_series,
            }
        ).write_parquet(bad_hist_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
        with pytest.raises(ValueError, match="history_item_indices must be List of integer"):
            load_demo_catalog(bad_hist_dir)

    # Non-numeric, null, or non-finite popularity_score in popularity.parquet.
    non_numeric_pop_dir = _write_test_artifacts(tmp_path / "non_numeric_pop")
    pl.DataFrame(
        {
            "country": [GLOBAL_COUNTRY_KEY],
            "stock_code": ["SKU_1"],
            "popularity_score": ["high"],
        }
    ).write_parquet(non_numeric_pop_dir / POPULARITY_ARTIFACT_FILENAME)
    with pytest.raises(ValueError, match="popularity_score must be numeric"):
        load_demo_catalog(non_numeric_pop_dir)

    for idx, bad_score in enumerate((None, float("nan"), float("inf"), float("-inf"))):
        bad_pop_val_dir = _write_test_artifacts(tmp_path / f"bad_pop_val_{idx}")
        pl.DataFrame(
            {
                "country": [GLOBAL_COUNTRY_KEY],
                "stock_code": ["SKU_1"],
                "popularity_score": pl.Series([bad_score], dtype=pl.Float64),
            }
        ).write_parquet(bad_pop_val_dir / POPULARITY_ARTIFACT_FILENAME)
        with pytest.raises(ValueError, match="non-finite or null popularity_score"):
            load_demo_catalog(bad_pop_val_dir)


def test_sample_weighted_without_replacement_handles_full_normal_and_skewed_draws():
    items = ("A", "B", "C")
    full = _sample_weighted_without_replacement(items, (1.0, 1.0, 1.0), 5, random.Random(1))
    assert len(full) == 3
    assert set(full) == set(items)

    normal = _sample_weighted_without_replacement(items, (0.5, 0.3, 0.2), 2, random.Random(2))
    assert len(normal) == 2
    assert len(set(normal)) == 2

    skewed = _sample_weighted_without_replacement(items, (1e12, 1e-12, 1e-12), 2, random.Random(3))
    assert len(skewed) == 2
    assert len(set(skewed)) == 2
    assert skewed[0] == "A"


def test_build_random_rank_payload_follows_distributions_cold_start_and_oov():
    catalog = DemoCatalog(
        customer_ids=(12346, 12347),
        customer_weights=(5.0, 1.0),
        countries=("United Kingdom", "Australia"),
        country_weights=(0.9194, 0.0018),
        stock_codes=("A", "B", "C", "D", "E"),
        item_weights=(1.0, 0.8, 0.5, 0.2, 0.1),
    )

    warm_payload = build_random_rank_payload(
        catalog,
        random.Random(42),
        cold_start_ratio=0.0,
        min_candidates=5,
        max_candidates=30,
        oov_item_probability=0.0,
    )
    assert warm_payload["customer_id"] in catalog.customer_ids
    assert warm_payload["country"] in catalog.countries
    assert 1 <= warm_payload["month"] <= 12
    assert len(warm_payload["candidate_stock_codes"]) == 5
    assert not any(code.startswith(SYNTHETIC_OOV_SKU_PREFIX) for code in warm_payload["candidate_stock_codes"])

    oov_payload = build_random_rank_payload(
        catalog,
        random.Random(42),
        cold_start_ratio=0.0,
        min_candidates=3,
        max_candidates=5,
        oov_item_probability=1.0,
    )
    assert oov_payload["candidate_stock_codes"][-1].startswith(SYNTHETIC_OOV_SKU_PREFIX)

    rng = random.Random(99)
    cold_samples = [
        build_random_rank_payload(
            catalog,
            rng,
            cold_start_ratio=1.0,
            min_candidates=2,
            max_candidates=4,
            oov_item_probability=0.0,
        )
        for _ in range(40)
    ]
    anonymous_count = sum(1 for p in cold_samples if "customer_id" not in p)
    synthetic_id_count = sum(1 for p in cold_samples if p.get("customer_id", 0) > max(catalog.customer_ids))
    country_counts = Counter(p["country"] for p in cold_samples)
    q4_count = sum(1 for p in cold_samples if p["month"] in (10, 11, 12))

    assert anonymous_count > 0
    assert synthetic_id_count > 0
    assert anonymous_count + synthetic_id_count == len(cold_samples)
    assert country_counts["United Kingdom"] > country_counts["Australia"]
    assert q4_count > 5


@pytest.mark.parametrize(
    ("kwargs", "error_pattern"),
    [
        ({"cold_start_ratio": -0.1}, "between 0.0 and 1.0"),
        ({"cold_start_ratio": 1.1}, "between 0.0 and 1.0"),
        ({"cold_start_ratio": math.nan}, "between 0.0 and 1.0"),
        ({"cold_start_ratio": True}, "between 0.0 and 1.0"),
        ({"oov_item_probability": -0.5}, "between 0.0 and 1.0"),
        ({"min_candidates": 0}, "integer >= 1"),
        ({"min_candidates": True}, "integer >= 1"),
        ({"max_candidates": 0}, "integer >= 1"),
        ({"min_candidates": 5, "max_candidates": 3}, "must be >= min_candidates"),
    ],
)
def test_build_random_rank_payload_validates_arguments(kwargs: dict, error_pattern: str):
    catalog = DemoCatalog(
        customer_ids=(1,),
        customer_weights=(1.0,),
        countries=("France",),
        country_weights=(1.0,),
        stock_codes=("A", "B"),
        item_weights=(1.0, 0.5),
    )
    with pytest.raises(ValueError, match=error_pattern):
        build_random_rank_payload(catalog, random.Random(1), **kwargs)


def test_check_api_ready_handles_ok_unready_and_connection_errors():
    ok_client = httpx.Client(
        base_url=DEFAULT_API_URL,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"status": "ready"})),
    )
    check_api_ready(ok_client)

    unready_client = httpx.Client(
        base_url=DEFAULT_API_URL,
        transport=httpx.MockTransport(lambda request: httpx.Response(503)),
    )
    with pytest.raises(RuntimeError, match="HTTP 503"):
        check_api_ready(unready_client)

    def _raise_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    unreachable_client = httpx.Client(
        base_url=DEFAULT_API_URL,
        transport=httpx.MockTransport(_raise_connect),
    )
    with pytest.raises(RuntimeError, match="not reachable"):
        check_api_ready(unreachable_client)


def test_run_demo_traffic_collects_mixed_model_metrics_and_paces_requests():
    catalog = DemoCatalog(
        customer_ids=(12346, 12347),
        customer_weights=(2.0, 1.0),
        countries=("United Kingdom", "Australia"),
        country_weights=(0.9, 0.1),
        stock_codes=("S1", "S2", "S3", "S4", "S5"),
        item_weights=(1.0, 0.8, 0.6, 0.4, 0.2),
    )
    received_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ready":
            return httpx.Response(200, json={"status": "ready"})
        payload = json.loads(request.content.decode("utf-8"))
        received_payloads.append(payload)
        cid = payload.get("customer_id")
        is_cold = cid is None or cid not in catalog.customer_ids
        return httpx.Response(
            200,
            json={
                "items": [],
                "model_used": "popularity" if is_cold else "dcn",
                "is_cold_start": is_cold,
                "num_candidates": len(payload["candidate_stock_codes"]),
                "num_unknown_candidates": 0,
                "latency_ms": 1.0,
            },
        )

    clock = _FakeClock(initial=0.0, step_on_call=0.01)
    client = httpx.Client(base_url=DEFAULT_API_URL, transport=httpx.MockTransport(handler))

    summary = run_demo_traffic(
        catalog=catalog,
        duration_seconds=2.0,
        requests_per_second=5.0,
        cold_start_ratio=0.5,
        min_candidates=2,
        max_candidates=4,
        oov_item_probability=0.0,
        seed=7,
        client=client,
        clock=clock,
        sleep_fn=clock.sleep,
    )

    assert summary.total_requests == len(received_payloads)
    assert summary.total_requests >= 6
    assert summary.succeeded_requests == summary.total_requests
    assert summary.failed_requests == 0
    assert summary.dcn_requests + summary.popularity_requests == summary.succeeded_requests
    assert summary.dcn_requests >= 1
    assert summary.popularity_requests >= 1
    assert summary.mean_latency_ms > 0.0
    assert summary.p95_latency_ms >= summary.mean_latency_ms
    assert len(clock.sleeps) >= 1


def test_run_demo_traffic_handles_http_failures_and_zero_successes():
    catalog = DemoCatalog(
        customer_ids=(1,),
        customer_weights=(1.0,),
        countries=("France",),
        country_weights=(1.0,),
        stock_codes=("A", "B"),
        item_weights=(1.0, 0.5),
    )
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        if request.url.path == "/ready":
            return httpx.Response(200, json={"status": "ready"})
        call_count += 1
        if call_count == 1:
            return httpx.Response(500, json={"detail": "error"})
        if call_count == 2:
            return httpx.Response(200, content=b"<html>not json</html>")
        if call_count == 3:
            return httpx.Response(200, json=["not", "a", "dict"])
        raise httpx.ConnectError("transient failure", request=request)

    clock = _FakeClock(initial=0.0, step_on_call=0.05)
    client = httpx.Client(base_url=DEFAULT_API_URL, transport=httpx.MockTransport(handler))

    summary = run_demo_traffic(
        catalog=catalog,
        duration_seconds=2.0,
        requests_per_second=2.0,
        seed=1,
        client=client,
        clock=clock,
        sleep_fn=clock.sleep,
    )

    assert summary.total_requests == 4
    assert summary.succeeded_requests == 0
    assert summary.failed_requests == 4
    assert summary.mean_latency_ms == 0.0
    assert summary.p95_latency_ms == 0.0


def test_run_demo_traffic_stops_cleanly_on_keyboard_interrupt():
    catalog = DemoCatalog(
        customer_ids=(1,),
        customer_weights=(1.0,),
        countries=("France",),
        country_weights=(1.0,),
        stock_codes=("A", "B"),
        item_weights=(1.0, 0.5),
    )
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/ready":
            return httpx.Response(200, json={"status": "ready"})
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return httpx.Response(200, json={"model_used": "dcn"})

    clock = _FakeClock(initial=0.0, step_on_call=0.05)
    client = httpx.Client(base_url=DEFAULT_API_URL, transport=httpx.MockTransport(handler))

    summary = run_demo_traffic(
        catalog=catalog,
        duration_seconds=10.0,
        requests_per_second=10.0,
        seed=3,
        client=client,
        clock=clock,
        sleep_fn=clock.sleep,
    )

    assert summary.total_requests == 2
    assert summary.succeeded_requests == 1
    assert summary.dcn_requests == 1


def test_run_demo_traffic_creates_managed_client_when_none_supplied(monkeypatch):
    catalog = DemoCatalog(
        customer_ids=(1,),
        customer_weights=(1.0,),
        countries=("France",),
        country_weights=(1.0,),
        stock_codes=("A", "B"),
        item_weights=(1.0, 0.5),
    )
    created_clients: list[tuple[str, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ready":
            return httpx.Response(200, json={"status": "ready"})
        return httpx.Response(200, json={"model_used": "dcn"})

    real_client = httpx.Client

    def fake_client(*, base_url: str, timeout: float) -> httpx.Client:
        created_clients.append((base_url, timeout))
        return real_client(base_url=base_url, timeout=timeout, transport=httpx.MockTransport(handler))

    monkeypatch.setattr("scripts.demo_traffic.httpx.Client", fake_client)
    clock = _FakeClock(initial=0.0, step_on_call=0.3)

    summary = run_demo_traffic(
        api_url="http://localhost:8000/",
        catalog=catalog,
        duration_seconds=0.8,
        requests_per_second=5.0,
        timeout_seconds=2.5,
        clock=clock,
        sleep_fn=clock.sleep,
    )

    assert created_clients == [("http://localhost:8000", 2.5)]
    assert summary.succeeded_requests >= 1


@pytest.mark.parametrize(
    ("kwargs", "error_pattern"),
    [
        ({"api_url": "   "}, "api_url must not be empty"),
        ({"duration_seconds": 0.0}, "duration_seconds"),
        ({"duration_seconds": True}, "duration_seconds"),
        ({"requests_per_second": -2.0}, "requests_per_second"),
        ({"cold_start_ratio": 2.0}, "cold_start_ratio"),
        ({"oov_item_probability": -0.1}, "oov_item_probability"),
        ({"min_candidates": 0}, "min_candidates"),
        ({"min_candidates": 10, "max_candidates": 5}, "must be >= min_candidates"),
        ({"timeout_seconds": math.inf}, "timeout_seconds"),
        ({"seed": True}, "seed must be an integer or None"),
    ],
)
def test_run_demo_traffic_validates_inputs(kwargs: dict, error_pattern: str):
    catalog = DemoCatalog(
        customer_ids=(1,),
        customer_weights=(1.0,),
        countries=("France",),
        country_weights=(1.0,),
        stock_codes=("A",),
        item_weights=(1.0,),
    )
    with pytest.raises(ValueError, match=error_pattern):
        run_demo_traffic(catalog=catalog, **kwargs)


def test_resolve_demo_settings_handles_normal_alert_and_override_modes():
    parser = build_parser()

    normal = resolve_demo_settings(parser.parse_args([]))
    assert normal.requests_per_second == DEFAULT_REQUESTS_PER_SECOND
    assert normal.cold_start_ratio == DEFAULT_COLD_START_RATIO
    assert normal.min_candidates == DEFAULT_MIN_CANDIDATES
    assert normal.max_candidates == DEFAULT_MAX_CANDIDATES
    assert normal.oov_item_probability == DEFAULT_OOV_ITEM_PROBABILITY

    alert = resolve_demo_settings(parser.parse_args(["--trigger-alerts"]))
    assert alert.requests_per_second == ALERT_DEMO_REQUESTS_PER_SECOND
    assert alert.cold_start_ratio == ALERT_DEMO_COLD_START_RATIO
    assert alert.min_candidates == ALERT_DEMO_MIN_CANDIDATES
    assert alert.max_candidates == ALERT_DEMO_MAX_CANDIDATES
    assert alert.oov_item_probability == ALERT_DEMO_OOV_ITEM_PROBABILITY

    alert_override = resolve_demo_settings(
        parser.parse_args(["--trigger-alerts", "--rate", "12", "--cold-start-ratio", "0.95"])
    )
    assert alert_override.requests_per_second == 12.0
    assert alert_override.cold_start_ratio == 0.95


def test_format_summary_handles_populated_and_empty_runs():
    populated = format_summary(
        DemoSummary(
            total_requests=10,
            succeeded_requests=8,
            failed_requests=2,
            dcn_requests=6,
            popularity_requests=2,
            elapsed_seconds=2.5,
            mean_latency_ms=4.25,
            p95_latency_ms=9.5,
        )
    )
    assert "10 total (8 succeeded, 2 failed)" in populated
    assert "DCN=6, Popularity=2 (25.0% cold-start)" in populated
    assert "mean=4.25, p95=9.50" in populated

    empty = format_summary(
        DemoSummary(
            total_requests=0,
            succeeded_requests=0,
            failed_requests=0,
            dcn_requests=0,
            popularity_requests=0,
            elapsed_seconds=0.0,
            mean_latency_ms=0.0,
            p95_latency_ms=0.0,
        )
    )
    assert "(0.0% cold-start)" in empty


def test_main_runs_normal_and_alert_modes_and_reports_errors(tmp_path: Path, monkeypatch, capsys):
    models_dir = _write_test_artifacts(tmp_path / "models")
    captured_kwargs: list[dict] = []
    expected_summary = DemoSummary(
        total_requests=4,
        succeeded_requests=4,
        failed_requests=0,
        dcn_requests=3,
        popularity_requests=1,
        elapsed_seconds=1.0,
        mean_latency_ms=2.0,
        p95_latency_ms=3.0,
    )

    def fake_run(**kwargs) -> DemoSummary:
        captured_kwargs.append(kwargs)
        return expected_summary

    monkeypatch.setattr("scripts.demo_traffic.run_demo_traffic", fake_run)

    exit_code = main(["--models-dir", str(models_dir), "--duration", "1", "--rate", "4", "--seed", "9"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert GRAFANA_DASHBOARD_URL in captured.out
    assert PROMETHEUS_ALERTS_URL not in captured.out
    assert "DCN=3, Popularity=1 (25.0% cold-start)" in captured.out

    alert_exit_code = main(["--models-dir", str(models_dir), "--duration", "20", "--trigger-alerts"])
    alert_captured = capsys.readouterr()
    assert alert_exit_code == 0
    assert PROMETHEUS_ALERTS_URL in alert_captured.out
    assert ALERTMANAGER_URL in alert_captured.out
    assert captured_kwargs[-1]["cold_start_ratio"] == ALERT_DEMO_COLD_START_RATIO
    assert captured_kwargs[-1]["requests_per_second"] == ALERT_DEMO_REQUESTS_PER_SECOND

    error_exit_code = main(["--models-dir", str(tmp_path / "missing_models")])
    error_captured = capsys.readouterr()
    assert error_exit_code == 1
    assert "Error:" in error_captured.err

    blank_exit_code = main(["--models-dir", ""])
    blank_captured = capsys.readouterr()
    assert blank_exit_code == 1
    assert "models_dir must not be empty" in blank_captured.err

    corrupt_cli_dir = _write_test_artifacts(tmp_path / "corrupt_cli_models")
    (corrupt_cli_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME).write_bytes(b"corrupt")
    corrupt_exit_code = main(["--models-dir", str(corrupt_cli_dir)])
    corrupt_captured = capsys.readouterr()
    assert corrupt_exit_code == 1
    assert "Corrupt customer histories artifact" in corrupt_captured.err
