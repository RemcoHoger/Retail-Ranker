"""Live end-to-end integration tests targeting the running Docker Compose monitoring stack.

Targets ``API_BASE_URL`` (default ``http://localhost:8000``), ``PROMETHEUS_URL``
(default ``http://localhost:9090``), ``ALERTMANAGER_URL`` (default
``http://localhost:9093``), and ``GRAFANA_URL`` (default ``http://localhost:3000``).
Tests skip automatically when the live stack is unreachable so ``make test``
remains fast and self-contained when containers are not running.
"""

import json
import math
import os
from pathlib import Path
import re
import time

import httpx
import polars as pl
import pytest

from configs.configs import PathsConfig
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    MAPPINGS_ARTIFACT_FILENAME,
)
from scripts.profile_resources import collect_prometheus_stats

pytestmark = pytest.mark.live

REPO_ROOT = Path(__file__).resolve().parents[2]
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
PROMETHEUS_URL = os.environ.get("PROMETHEUS_URL", "http://localhost:9090").rstrip("/")
ALERTMANAGER_URL = os.environ.get("ALERTMANAGER_URL", "http://localhost:9093").rstrip("/")
GRAFANA_URL = os.environ.get("GRAFANA_URL", "http://localhost:3000").rstrip("/")


@pytest.fixture(scope="session", autouse=True)
def _require_live_monitoring_stack() -> None:
    """Skip live monitoring tests cleanly when the Docker Compose stack is not running."""
    probes = (
        ("API", f"{API_BASE_URL}/ready"),
        ("Prometheus", f"{PROMETHEUS_URL}/-/ready"),
        ("AlertManager", f"{ALERTMANAGER_URL}/-/ready"),
        ("Grafana", f"{GRAFANA_URL}/api/health"),
    )
    for service_name, url in probes:
        try:
            resp = httpx.get(url, timeout=2.0)
            if resp.status_code != 200:
                pytest.skip(f"{service_name} not ready at {url} (HTTP {resp.status_code})")
        except httpx.HTTPError as exc:
            pytest.skip(f"{service_name} not reachable at {url}: {exc}")


def _load_dynamic_sample_context() -> tuple[int, str, list[str]]:
    """Read a real returning customer, country, and catalog candidates from ``models/``."""
    models_dir = REPO_ROOT / PathsConfig.models_dir
    mappings_path = models_dir / MAPPINGS_ARTIFACT_FILENAME
    histories_path = models_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME
    if not mappings_path.is_file() or not histories_path.is_file():
        pytest.skip("Serving artifacts in models/ are required for dynamic request construction")

    mappings = json.loads(mappings_path.read_text(encoding="utf-8"))
    candidates = list(mappings["item_to_idx"].keys())[:5]
    country = next(iter(mappings["country_to_idx"].keys()))
    histories_df = pl.read_parquet(histories_path)
    returning_cid = int(
        histories_df.filter(pl.col("history_item_indices").list.eval(pl.element() > 0).list.any())
        .select("customer_id")
        .head(1)
        .item()
    )
    return returning_cid, country, candidates


def _extract_counter_sum(metrics_text: str, metric_name: str, **labels: str) -> float:
    """Sum metric samples matching ``metric_name`` and optional exact label key-values."""
    total = 0.0
    for line in metrics_text.splitlines():
        if not line.startswith(f"{metric_name}{{"):
            continue
        if all(f'{k}="{v}"' in line for k, v in labels.items()):
            match = re.search(r"\}\s+([0-9eE.+\-]+)$", line)
            if match:
                total += float(match.group(1))
    return total


def test_live_api_endpoints_dynamic_ranking_and_metrics():
    returning_cid, country, candidates = _load_dynamic_sample_context()

    with httpx.Client(base_url=API_BASE_URL, timeout=5.0) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        before_metrics = client.get("/metrics").text
        dcn_before = _extract_counter_sum(
            before_metrics, "rank_requests_total", model_used="dcn", is_cold_start="false"
        )
        pop_before = _extract_counter_sum(
            before_metrics, "rank_requests_total", model_used="popularity", is_cold_start="true"
        )
        score_count_before = _extract_counter_sum(before_metrics, "predicted_score_count", model_used="dcn")

        # Returning customer -> DCN with descending scores.
        dcn_resp = client.post(
            "/v1/rank",
            json={
                "customer_id": returning_cid,
                "country": country,
                "month": 11,
                "candidate_stock_codes": candidates,
            },
        )
        assert dcn_resp.status_code == 200, dcn_resp.text
        dcn_body = dcn_resp.json()
        assert dcn_body["model_used"] == "dcn"
        assert dcn_body["is_cold_start"] is False
        scores = [item["score"] for item in dcn_body["items"]]
        assert scores == sorted(scores, reverse=True)

        # Unknown / omitted customer -> Popularity fallback.
        cold_resp = client.post(
            "/v1/rank",
            json={"country": country, "candidate_stock_codes": candidates},
        )
        assert cold_resp.status_code == 200, cold_resp.text
        cold_body = cold_resp.json()
        assert cold_body["model_used"] == "popularity"
        assert cold_body["is_cold_start"] is True

        # Invalid payload -> 422.
        invalid_resp = client.post("/v1/rank", json={"candidate_stock_codes": candidates, "month": 13})
        assert invalid_resp.status_code == 422

        after_metrics = client.get("/metrics").text
        assert (
            _extract_counter_sum(after_metrics, "rank_requests_total", model_used="dcn", is_cold_start="false")
            >= dcn_before + 1.0
        )
        assert (
            _extract_counter_sum(after_metrics, "rank_requests_total", model_used="popularity", is_cold_start="true")
            >= pop_before + 1.0
        )
        assert _extract_counter_sum(
            after_metrics, "predicted_score_count", model_used="dcn"
        ) >= score_count_before + len(candidates)


def test_live_prometheus_scrapes_api_and_alert_fires_to_alertmanager():
    _, country, candidates = _load_dynamic_sample_context()

    # Wait until Prometheus sees retail-ranker-api as UP and loads the alert rule.
    deadline = time.monotonic() + 20.0
    target_up = False
    while time.monotonic() < deadline:
        targets = httpx.get(f"{PROMETHEUS_URL}/api/v1/targets", timeout=3.0).json()
        active = targets["data"]["activeTargets"]
        if any(t.get("labels", {}).get("job") == "retail-ranker-api" and t.get("health") == "up" for t in active):
            target_up = True
            break
        time.sleep(1.0)
    assert target_up, "Prometheus did not mark retail-ranker-api target UP"

    rules_resp = httpx.get(f"{PROMETHEUS_URL}/api/v1/rules", timeout=3.0).json()
    rule_names = {rule["name"] for group in rules_resp["data"]["groups"] for rule in group.get("rules", [])}
    assert "HighColdStartFallbackRatio" in rule_names

    # Send enough cold-start requests to guarantee > 50% ratio and >= 5 requests in 5m.
    with httpx.Client(base_url=API_BASE_URL, timeout=5.0) as client:
        for _ in range(8):
            resp = client.post("/v1/rank", json={"country": country, "candidate_stock_codes": candidates})
            assert resp.status_code == 200

    # Wait for scrape + for:15s + AlertManager notification (eval every 5s).
    alert_deadline = time.monotonic() + 45.0
    prom_firing = False
    am_active = False
    while time.monotonic() < alert_deadline:
        prom_alerts = httpx.get(f"{PROMETHEUS_URL}/api/v1/alerts", timeout=3.0).json()["data"]["alerts"]
        prom_firing = any(
            a.get("labels", {}).get("alertname") == "HighColdStartFallbackRatio" and a.get("state") == "firing"
            for a in prom_alerts
        )
        if prom_firing:
            am_alerts = httpx.get(f"{ALERTMANAGER_URL}/api/v2/alerts", timeout=3.0).json()
            am_active = any(
                a.get("labels", {}).get("alertname") == "HighColdStartFallbackRatio"
                and a.get("status", {}).get("state") == "active"
                for a in am_alerts
            )
            if am_active:
                break
        time.sleep(2.0)

    assert prom_firing, "HighColdStartFallbackRatio did not reach firing state in Prometheus"
    assert am_active, "HighColdStartFallbackRatio did not arrive in AlertManager"


def _extract_grafana_numeric_values(result_payload: dict) -> list[float]:
    """Extract all finite numeric sample values from a Grafana ``/api/ds/query`` ref result."""
    extracted: list[float] = []
    for frame in result_payload.get("frames") or []:
        fields = frame.get("schema", {}).get("fields", [])
        columns = frame.get("data", {}).get("values", [])
        for field, col_values in zip(fields, columns, strict=False):
            if field.get("type") == "number":
                for val in col_values:
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                        extracted.append(float(val))
    return extracted


def test_live_grafana_provisions_prometheus_datasource_and_dashboard():
    with httpx.Client(base_url=GRAFANA_URL, timeout=5.0) as client:
        assert client.get("/api/health").status_code == 200

        ds_resp = client.get("/api/datasources/uid/prometheus")
        assert ds_resp.status_code == 200, ds_resp.text
        ds = ds_resp.json()
        assert ds["type"] == "prometheus"
        assert ds["url"] == "http://prometheus:9090"

        dash_resp = client.get("/api/dashboards/uid/retail-ranker-overview")
        assert dash_resp.status_code == 200, dash_resp.text
        panels = dash_resp.json()["dashboard"]["panels"]
        assert len(panels) >= 1

        # Execute a real PromQL query through Grafana's datasource proxy, polling briefly
        # so standalone runs on a freshly booted stack wait for Prometheus's first scrape.
        deadline = time.monotonic() + 15.0
        last_result: dict = {}
        target_up_via_grafana = False
        while time.monotonic() < deadline:
            query_resp = client.post(
                "/api/ds/query",
                json={
                    "queries": [
                        {
                            "refId": "A",
                            "datasource": {"type": "prometheus", "uid": "prometheus"},
                            "expr": 'up{job="retail-ranker-api"}',
                            "instant": True,
                        }
                    ],
                    "from": "now-5m",
                    "to": "now",
                },
            )
            assert query_resp.status_code == 200, query_resp.text
            last_result = query_resp.json()["results"]["A"]
            assert "error" not in last_result, last_result
            if 1.0 in _extract_grafana_numeric_values(last_result):
                target_up_via_grafana = True
                break
            time.sleep(1.0)

        assert target_up_via_grafana, (
            f'Expected up{{job="retail-ranker-api"}} == 1.0 via Grafana /api/ds/query proxy: {last_result}'
        )


def test_live_grafana_dashboard_promql_queries_and_profile_resources():
    returning_cid, country, candidates = _load_dynamic_sample_context()
    dashboard_path = REPO_ROOT / "infra" / "grafana" / "dashboards" / "retail_ranker.json"
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    panel_queries = [
        (panel["id"], panel["title"], target["expr"]) for panel in dashboard["panels"] for target in panel["targets"]
    ]
    assert len(dashboard["panels"]) == 6
    assert len(panel_queries) == 7

    # Continuously send returning and cold-start traffic across scrape intervals so rate()
    # and histogram_quantile() queries observe strictly positive deltas (avoiding 0/0 NaN).
    deadline = time.monotonic() + 30.0
    last_unready: list[str] = []
    with httpx.Client(base_url=API_BASE_URL, timeout=5.0) as api_client:
        while time.monotonic() < deadline:
            assert (
                api_client.post(
                    "/v1/rank",
                    json={
                        "customer_id": returning_cid,
                        "country": country,
                        "month": 11,
                        "candidate_stock_codes": candidates,
                    },
                ).status_code
                == 200
            )
            assert (
                api_client.post(
                    "/v1/rank",
                    json={"country": country, "candidate_stock_codes": candidates},
                ).status_code
                == 200
            )

            last_unready = []
            for panel_id, title, expr in panel_queries:
                resp = httpx.get(
                    f"{PROMETHEUS_URL}/api/v1/query",
                    params={"query": expr},
                    timeout=3.0,
                )
                assert resp.status_code == 200, f"Panel {panel_id} ({title}) HTTP {resp.status_code}: {resp.text}"
                payload = resp.json()
                assert payload["status"] == "success", f"Panel {panel_id} ({title}) PromQL error: {payload}"
                results = payload["data"]["result"]
                if not results:
                    last_unready.append(f"Panel {panel_id} ({title}) empty: {expr}")
                    continue

                non_finite = [s["value"] for s in results if not math.isfinite(float(s["value"][1]))]
                if non_finite:
                    last_unready.append(f"Panel {panel_id} ({title}) non-finite {non_finite}: {expr}")
                    continue

                if panel_id == 4:
                    models_seen = {sample.get("metric", {}).get("model_used") for sample in results}
                    if not {"dcn", "popularity"}.issubset(models_seen):
                        last_unready.append(
                            f"Panel {panel_id} ({title}) missing model_used series (got {sorted(models_seen)}): {expr}"
                        )

            if not last_unready:
                break
            time.sleep(2.0)

    assert not last_unready, f"Dashboard PromQL queries not ready before deadline: {last_unready}"

    stats = collect_prometheus_stats(PROMETHEUS_URL)
    assert stats.available is True
    assert stats.error is None
    assert stats.rss_mib is not None and stats.rss_mib > 0.0
    assert stats.cpu_cores_1m is not None and stats.cpu_cores_1m >= 0.0
