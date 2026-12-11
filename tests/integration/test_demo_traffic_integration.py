"""Integration tests driving ``scripts/demo_traffic.py`` against real FastAPI serving.

Verifies ``load_demo_catalog`` + ``run_demo_traffic`` against an in-process
``TestClient(create_app(...))`` with zero mocked endpoints, confirming zero
request failures and exact Prometheus ``rank_requests_total`` counter parity.
"""

from pathlib import Path
import re

from fastapi.testclient import TestClient

from configs.configs import APIConfig
from retail_ranker.api import create_app
from scripts.demo_traffic import (
    ALERT_DEMO_COLD_START_RATIO,
    ALERT_DEMO_OOV_ITEM_PROBABILITY,
    load_demo_catalog,
    run_demo_traffic,
)
from scripts.generate_synthetic_models import generate_synthetic_serving_bundle


class _SteppingClock:
    """Deterministic monotonic clock advancing cleanly on each tick and sleep."""

    def __init__(self, step_on_call: float = 0.005) -> None:
        self.now = 0.0
        self.step_on_call = step_on_call

    def __call__(self) -> float:
        current = self.now
        self.now += self.step_on_call
        return current

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _extract_counter_sum(metrics_text: str, metric_name: str, **labels: str) -> float:
    """Sum Prometheus text samples matching ``metric_name`` and exact label values."""
    total = 0.0
    for line in metrics_text.splitlines():
        if not line.startswith(f"{metric_name}{{"):
            continue
        if all(f'{key}="{value}"' in line for key, value in labels.items()):
            match = re.search(r"\}\s+([0-9eE.+\-]+)$", line)
            if match:
                total += float(match.group(1))
    return total


def test_demo_traffic_against_real_fastapi_app_has_zero_failures_and_prometheus_parity(tmp_path: Path) -> None:
    models_dir = generate_synthetic_serving_bundle(tmp_path / "models", seed=42)
    catalog = load_demo_catalog(models_dir)
    app = create_app(config=APIConfig(artifacts_dir=str(models_dir)))

    with TestClient(app) as client:
        before_metrics = client.get("/metrics").text
        dcn_before = _extract_counter_sum(before_metrics, "rank_requests_total", model_used="dcn")
        pop_before = _extract_counter_sum(before_metrics, "rank_requests_total", model_used="popularity")

        clock = _SteppingClock(step_on_call=0.005)
        summary = run_demo_traffic(
            catalog=catalog,
            duration_seconds=3.0,
            requests_per_second=5.0,
            cold_start_ratio=0.4,
            min_candidates=2,
            max_candidates=5,
            oov_item_probability=0.2,
            seed=42,
            client=client,
            clock=clock,
            sleep_fn=clock.sleep,
        )

        assert summary.total_requests >= 10
        assert summary.failed_requests == 0
        assert summary.succeeded_requests == summary.total_requests
        assert summary.dcn_requests >= 1
        assert summary.popularity_requests >= 1
        assert summary.dcn_requests + summary.popularity_requests == summary.succeeded_requests

        after_metrics = client.get("/metrics").text
        dcn_delta = _extract_counter_sum(after_metrics, "rank_requests_total", model_used="dcn") - dcn_before
        pop_delta = _extract_counter_sum(after_metrics, "rank_requests_total", model_used="popularity") - pop_before

        assert dcn_delta == float(summary.dcn_requests)
        assert pop_delta == float(summary.popularity_requests)
        assert dcn_delta + pop_delta == float(summary.succeeded_requests)


def test_demo_traffic_alert_mode_exceeds_cold_start_threshold_against_real_fastapi(tmp_path: Path) -> None:
    models_dir = generate_synthetic_serving_bundle(tmp_path / "models_alert", seed=7)
    catalog = load_demo_catalog(models_dir)
    app = create_app(config=APIConfig(artifacts_dir=str(models_dir)))

    with TestClient(app) as client:
        before_metrics = client.get("/metrics").text
        cold_before = _extract_counter_sum(before_metrics, "rank_requests_total", is_cold_start="true")
        total_before = _extract_counter_sum(before_metrics, "rank_requests_total")
        unknown_candidates_before = _extract_counter_sum(before_metrics, "rank_candidates_total", status="unknown")
        total_candidates_before = _extract_counter_sum(before_metrics, "rank_candidates_total")

        clock = _SteppingClock(step_on_call=0.005)
        summary = run_demo_traffic(
            catalog=catalog,
            duration_seconds=2.5,
            requests_per_second=8.0,
            cold_start_ratio=ALERT_DEMO_COLD_START_RATIO,
            min_candidates=3,
            max_candidates=6,
            oov_item_probability=ALERT_DEMO_OOV_ITEM_PROBABILITY,
            seed=123,
            client=client,
            clock=clock,
            sleep_fn=clock.sleep,
        )

        assert summary.failed_requests == 0
        assert summary.total_requests >= 10

        after_metrics = client.get("/metrics").text
        cold_delta = _extract_counter_sum(after_metrics, "rank_requests_total", is_cold_start="true") - cold_before
        total_delta = _extract_counter_sum(after_metrics, "rank_requests_total") - total_before
        unknown_candidates_delta = (
            _extract_counter_sum(after_metrics, "rank_candidates_total", status="unknown") - unknown_candidates_before
        )
        total_candidates_delta = _extract_counter_sum(after_metrics, "rank_candidates_total") - total_candidates_before

        assert total_delta == float(summary.succeeded_requests)
        assert cold_delta / total_delta > 0.5
        assert total_candidates_delta >= 20
        assert unknown_candidates_delta / total_candidates_delta > 0.1
