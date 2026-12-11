"""Unit tests for ``scripts/demo_traffic.py``.

Verifies weighted catalog loading, Online Retail II-aligned synthetic payload
generation, weighted sampling fallback, readiness checks, failure accounting,
and alert-trigger setting resolution.
"""

from collections import Counter
import json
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
    DEFAULT_API_URL,
    DEFAULT_COLD_START_RATIO,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MIN_CANDIDATES,
    DEFAULT_OOV_ITEM_PROBABILITY,
    DEFAULT_REQUESTS_PER_SECOND,
    MIN_ITEM_WEIGHT,
    SYNTHETIC_OOV_SKU_PREFIX,
    DemoCatalog,
    _sample_weighted_without_replacement,
    build_parser,
    build_random_rank_payload,
    check_api_ready,
    load_demo_catalog,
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
    oov_codes = oov_payload["candidate_stock_codes"]
    assert not oov_codes[0].startswith(SYNTHETIC_OOV_SKU_PREFIX)
    assert all(code.startswith(SYNTHETIC_OOV_SKU_PREFIX) for code in oov_codes[1:])
    assert len(set(oov_codes)) == len(oov_codes)

    def _sample_oov_fraction(probability: float, seed: int) -> float:
        sample_rng = random.Random(seed)
        samples = [
            build_random_rank_payload(
                catalog,
                sample_rng,
                cold_start_ratio=0.0,
                min_candidates=5,
                max_candidates=5,
                oov_item_probability=probability,
            )["candidate_stock_codes"]
            for _ in range(100)
        ]
        unknown = sum(code.startswith(SYNTHETIC_OOV_SKU_PREFIX) for codes in samples for code in codes)
        total = sum(len(codes) for codes in samples)
        return unknown / total

    assert _sample_oov_fraction(ALERT_DEMO_OOV_ITEM_PROBABILITY, seed=7) > 0.10
    assert _sample_oov_fraction(DEFAULT_OOV_ITEM_PROBABILITY, seed=7) < 0.10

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
