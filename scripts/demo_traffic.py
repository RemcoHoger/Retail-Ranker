"""Generate synthetic inference traffic matching Online Retail II distributions.

Reads valid stock codes, countries, popularity scores, and returning customer
histories from the persisted serving bundle (``models/`` by default) and sends
synthetic ``POST /v1/rank`` requests whose country skew, Q4 seasonality,
popularity-weighted items, customer activity, basket sizes, OOV SKUs, and
cold-start rate mirror the Online Retail II dataset. Also provides a
``--trigger-alerts`` mode to trip the Prometheus ``HighColdStartFallbackRatio``
alert during live demos.

Examples:
    python -m scripts.demo_traffic
    python -m scripts.demo_traffic --duration 60 --rate 4 --cold-start-ratio 0.23
    python -m scripts.demo_traffic --trigger-alerts

Dependencies:
    - ``httpx`` and ``polars``
    - ``configs.configs.PathsConfig``
    - ``retail_ranker.features`` artifact filename and key constants
"""

import argparse
from collections.abc import Callable
import contextlib
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import httpx
import polars as pl

from configs.configs import PathsConfig
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    GLOBAL_COUNTRY_KEY,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)

DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_MODELS_DIR = Path(PathsConfig.models_dir)
DEFAULT_DURATION_SECONDS = 60.0
DEFAULT_REQUESTS_PER_SECOND = 4.0
DEFAULT_COLD_START_RATIO = 0.23
DEFAULT_MIN_CANDIDATES = 5
DEFAULT_MAX_CANDIDATES = 60
DEFAULT_OOV_ITEM_PROBABILITY = 0.03
DEFAULT_TIMEOUT_SECONDS = 5.0

CANDIDATE_COUNT_LOG_MU = 2.4
CANDIDATE_COUNT_LOG_SIGMA = 0.75
MIN_ITEM_WEIGHT = 0.05
OTHER_COUNTRY_TOTAL_SHARE = 0.015
SYNTHETIC_CUSTOMER_ID_OFFSET_MAX = 100_000
SYNTHETIC_OOV_SKU_PREFIX = "SYNTH_OOV_"
SYNTHETIC_OOV_SKU_MIN = 10_000
SYNTHETIC_OOV_SKU_MAX = 99_999
ANONYMOUS_COLD_START_SPLIT = 0.5
WEIGHTED_SAMPLE_MAX_ROUNDS = 3

ONLINE_RETAIL_COUNTRY_SHARES: dict[str, float] = {
    "United Kingdom": 0.9194,
    "EIRE": 0.0167,
    "Germany": 0.0165,
    "France": 0.0134,
    "Netherlands": 0.0048,
    "Spain": 0.0036,
    "Switzerland": 0.0030,
    "Belgium": 0.0029,
    "Portugal": 0.0025,
    "Australia": 0.0018,
}
ONLINE_RETAIL_MONTH_WEIGHTS: tuple[float, ...] = (
    0.0625,
    0.0535,
    0.0733,
    0.0599,
    0.0678,
    0.0720,
    0.0683,
    0.0643,
    0.0865,
    0.1123,
    0.1525,
    0.1272,
)

ALERT_DEMO_COLD_START_RATIO = 0.85
ALERT_DEMO_REQUESTS_PER_SECOND = 8.0
ALERT_DEMO_MIN_CANDIDATES = 20
ALERT_DEMO_MAX_CANDIDATES = 100
ALERT_DEMO_OOV_ITEM_PROBABILITY = 0.25

GRAFANA_DASHBOARD_URL = "http://localhost:3000/d/retail-ranker-overview"
PROMETHEUS_ALERTS_URL = "http://localhost:9090/alerts"
ALERTMANAGER_URL = "http://localhost:9093"
MIN_MONTH = 1
MAX_MONTH = 12
PERCENTILE_95 = 0.95
MILLISECONDS_PER_SECOND = 1000.0
HTTP_OK = 200
READY_ENDPOINT = "/ready"
RANK_ENDPOINT = "/v1/rank"
MODEL_DCN = "dcn"


@dataclass(frozen=True)
class DemoCatalog:
    """Weighted catalog of valid customers, countries, and stock codes for demo traffic.

    Attributes:
        customer_ids: Returning customer IDs with non-empty item histories.
        customer_weights: Positive sampling weights proportional to history length.
        countries: Supported customer country names from ``mappings.json``.
        country_weights: Empirical country weights aligned with Online Retail II.
        stock_codes: Supported item stock codes from ``mappings.json``.
        item_weights: Global popularity sampling weights floored at ``MIN_ITEM_WEIGHT``.
    """

    customer_ids: tuple[int, ...]
    customer_weights: tuple[float, ...]
    countries: tuple[str, ...]
    country_weights: tuple[float, ...]
    stock_codes: tuple[str, ...]
    item_weights: tuple[float, ...]


@dataclass(frozen=True)
class DemoRunSettings:
    """Resolved runtime parameters for a demo traffic invocation."""

    duration_seconds: float
    requests_per_second: float
    cold_start_ratio: float
    min_candidates: int
    max_candidates: int
    oov_item_probability: float


@dataclass(frozen=True)
class DemoSummary:
    """Aggregated summary statistics for a completed demo traffic run.

    Attributes:
        total_requests: Total number of ``POST /v1/rank`` requests attempted.
        succeeded_requests: Number of requests that returned HTTP 200.
        failed_requests: Number of requests that errored or returned non-200.
        dcn_requests: Count of successful requests served by the DCN ranker.
        popularity_requests: Count of successful requests served by Popularity.
        elapsed_seconds: Total wall/monotonic duration of the traffic loop.
        mean_latency_ms: Mean client-observed latency in milliseconds.
        p95_latency_ms: 95th-percentile client-observed latency in milliseconds.
    """

    total_requests: int
    succeeded_requests: int
    failed_requests: int
    dcn_requests: int
    popularity_requests: int
    elapsed_seconds: float
    mean_latency_ms: float
    p95_latency_ms: float


def _validate_positive_finite(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite real number strictly greater than zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return numeric


def _validate_ratio(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite real number in ``[0.0, 1.0]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number between 0.0 and 1.0, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or not (0.0 <= numeric <= 1.0):
        raise ValueError(f"{name} must be a finite number between 0.0 and 1.0, got {value!r}")
    return numeric


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is an integer ``>= 1`` (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def _compute_country_weights(countries: tuple[str, ...]) -> tuple[float, ...]:
    """Map catalog countries to empirical Online Retail II shares (uniform fallback if disjoint)."""
    if not any(country in ONLINE_RETAIL_COUNTRY_SHARES for country in countries):
        return (1.0,) * len(countries)

    other_count = sum(1 for country in countries if country not in ONLINE_RETAIL_COUNTRY_SHARES)
    other_weight = OTHER_COUNTRY_TOTAL_SHARE / other_count if other_count > 0 else 0.0
    return tuple(ONLINE_RETAIL_COUNTRY_SHARES.get(country, other_weight) for country in countries)


def _sample_weighted_without_replacement(
    items: tuple[str, ...],
    weights: tuple[float, ...],
    count: int,
    rng: random.Random,
) -> list[str]:
    """Sample ``count`` distinct items weighted by ``weights`` without replacement."""
    if count >= len(items):
        return rng.sample(items, len(items))

    cum_weights = list(itertools.accumulate(weights))
    selected: dict[str, None] = {}
    for _ in range(WEIGHTED_SAMPLE_MAX_ROUNDS):
        remaining = count - len(selected)
        for item in rng.choices(items, cum_weights=cum_weights, k=remaining):
            selected.setdefault(item, None)
        if len(selected) >= count:
            break

    if len(selected) < count:
        unselected = [item for item in items if item not in selected]
        for item in rng.sample(unselected, count - len(selected)):
            selected[item] = None

    return list(selected.keys())


def _read_parquet_artifact(path: Path, artifact_name: str) -> pl.DataFrame:
    """Read a serving Parquet artifact, converting Polars read errors to ``ValueError``."""
    try:
        return pl.read_parquet(path)
    except pl.exceptions.PolarsError as exc:
        raise ValueError(f"Corrupt {artifact_name} artifact {path}: {exc}") from exc


def load_demo_catalog(models_dir: str | Path = DEFAULT_MODELS_DIR) -> DemoCatalog:
    """Load weighted customer IDs, countries, and stock codes from ``models_dir``.

    Args:
        models_dir: Directory containing ``mappings.json``,
            ``customer_histories.parquet``, and ``popularity.parquet``.

    Returns:
        Populated ``DemoCatalog`` with Online Retail II aligned sampling weights.

    Raises:
        ValueError: If ``models_dir`` is blank, any artifact is corrupt or has
            invalid schema/dtypes/non-finite weights, or any required slice is empty.
        FileNotFoundError: If any required serving artifact is missing.
    """
    if not isinstance(models_dir, (str, Path)) or not str(models_dir).strip():
        raise ValueError("models_dir must not be empty.")

    resolved_dir = Path(models_dir)
    mappings_path = resolved_dir / MAPPINGS_ARTIFACT_FILENAME
    histories_path = resolved_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME
    popularity_path = resolved_dir / POPULARITY_ARTIFACT_FILENAME

    if not mappings_path.is_file():
        raise FileNotFoundError(f"Missing mappings artifact: {mappings_path}")
    if not histories_path.is_file():
        raise FileNotFoundError(f"Missing customer histories artifact: {histories_path}")
    if not popularity_path.is_file():
        raise FileNotFoundError(f"Missing popularity artifact: {popularity_path}")

    mappings = json.loads(mappings_path.read_text(encoding="utf-8"))
    if (
        not isinstance(mappings, dict)
        or not isinstance(mappings.get("item_to_idx"), dict)
        or not isinstance(mappings.get("country_to_idx"), dict)
    ):
        raise ValueError(
            f'Malformed mappings artifact {mappings_path}: expected "item_to_idx" and "country_to_idx" dicts'
        )
    stock_codes = tuple(str(code) for code in mappings["item_to_idx"].keys())
    countries = tuple(str(country) for country in mappings["country_to_idx"].keys())

    histories_df = _read_parquet_artifact(histories_path, "customer histories")
    missing_hist_cols = {"customer_id", "history_item_indices"} - set(histories_df.columns)
    if missing_hist_cols:
        raise ValueError(
            f"Malformed customer histories artifact {histories_path}: missing columns {sorted(missing_hist_cols)}"
        )
    cid_dtype = histories_df.schema["customer_id"]
    if not cid_dtype.is_integer():
        raise ValueError(
            f"Malformed customer histories artifact {histories_path}: customer_id must be integer, got {cid_dtype}"
        )
    history_dtype = histories_df.schema["history_item_indices"]
    if not isinstance(history_dtype, pl.List) or not history_dtype.inner.is_integer():
        raise ValueError(
            f"Malformed customer histories artifact {histories_path}: "
            f"history_item_indices must be List of integer, got {history_dtype}"
        )

    returning_df = histories_df.with_columns(
        pl.col("history_item_indices").list.eval(pl.element() > 0).list.sum().alias("_positive_count")
    ).filter(pl.col("_positive_count") > 0)
    if returning_df.get_column("customer_id").null_count() > 0:
        raise ValueError(f"Null customer_id found in {histories_path}")
    customer_ids = tuple(int(cid) for cid in returning_df.get_column("customer_id").to_list())
    customer_weights = tuple(float(cnt) for cnt in returning_df.get_column("_positive_count").to_list())

    if not stock_codes:
        raise ValueError(f"No stock codes found in {mappings_path}")
    if not countries:
        raise ValueError(f"No countries found in {mappings_path}")
    if not customer_ids:
        raise ValueError(f"No returning customers with positive history found in {histories_path}")

    popularity_df = _read_parquet_artifact(popularity_path, "popularity")
    missing_pop_cols = {"country", "stock_code", "popularity_score"} - set(popularity_df.columns)
    if missing_pop_cols:
        raise ValueError(f"Malformed popularity artifact {popularity_path}: missing columns {sorted(missing_pop_cols)}")
    pop_score_dtype = popularity_df.schema["popularity_score"]
    if not pop_score_dtype.is_numeric():
        raise ValueError(
            f"Malformed popularity artifact {popularity_path}: popularity_score must be numeric, got {pop_score_dtype}"
        )

    global_pop = popularity_df.filter(pl.col("country") == GLOBAL_COUNTRY_KEY)
    pop_scores: dict[str, float] = {}
    for code, raw_score in zip(
        global_pop.get_column("stock_code").to_list(),
        global_pop.get_column("popularity_score").to_list(),
        strict=True,
    ):
        if raw_score is None or not math.isfinite(float(raw_score)):
            raise ValueError(
                f"Malformed popularity artifact {popularity_path}: non-finite or null popularity_score ({raw_score!r})"
            )
        pop_scores[code] = float(raw_score)
    item_weights = tuple(max(MIN_ITEM_WEIGHT, pop_scores.get(code, MIN_ITEM_WEIGHT)) for code in stock_codes)
    country_weights = _compute_country_weights(countries)

    return DemoCatalog(
        customer_ids=customer_ids,
        customer_weights=customer_weights,
        countries=countries,
        country_weights=country_weights,
        stock_codes=stock_codes,
        item_weights=item_weights,
    )


def build_random_rank_payload(
    catalog: DemoCatalog,
    rng: random.Random,
    *,
    cold_start_ratio: float = DEFAULT_COLD_START_RATIO,
    min_candidates: int = DEFAULT_MIN_CANDIDATES,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    oov_item_probability: float = DEFAULT_OOV_ITEM_PROBABILITY,
) -> dict[str, Any]:
    """Construct a synthetic ``POST /v1/rank`` payload following Online Retail II patterns.

    Args:
        catalog: Weighted customer IDs, countries, and stock codes.
        rng: Random number generator instance for deterministic sampling.
        cold_start_ratio: Probability in ``[0.0, 1.0]`` of generating a cold-start
            request (either anonymous or a synthetic unseen customer ID).
        min_candidates: Minimum number of candidate stock codes to sample.
        max_candidates: Maximum number of candidate stock codes to sample.
        oov_item_probability: Per-candidate probability of replacing each
            candidate after the first with a synthetic unseen stock code when at
            least two candidates are present (keeping at least one known item).

    Returns:
        Dictionary matching ``retail_ranker.api.schemas.RankRequest``.

    Raises:
        ValueError: If numeric bounds or ratios are invalid.
    """
    validated_ratio = _validate_ratio(cold_start_ratio, "cold_start_ratio")
    validated_oov_prob = _validate_ratio(oov_item_probability, "oov_item_probability")
    validated_min = _validate_positive_int(min_candidates, "min_candidates")
    validated_max = _validate_positive_int(max_candidates, "max_candidates")
    if validated_max < validated_min:
        raise ValueError(f"max_candidates ({validated_max}) must be >= min_candidates ({validated_min})")

    catalog_size = len(catalog.stock_codes)
    lower_bound = min(validated_min, catalog_size)
    upper_bound = min(validated_max, catalog_size)
    raw_count = round(rng.lognormvariate(CANDIDATE_COUNT_LOG_MU, CANDIDATE_COUNT_LOG_SIGMA))
    candidate_count = max(lower_bound, min(upper_bound, raw_count))

    candidates = _sample_weighted_without_replacement(
        catalog.stock_codes,
        catalog.item_weights,
        candidate_count,
        rng,
    )
    if len(candidates) >= 2 and validated_oov_prob > 0.0:
        oov_indices = [idx for idx in range(1, len(candidates)) if rng.random() < validated_oov_prob]
        if oov_indices:
            oov_ids = rng.sample(range(SYNTHETIC_OOV_SKU_MIN, SYNTHETIC_OOV_SKU_MAX + 1), k=len(oov_indices))
            for idx, oov_id in zip(oov_indices, oov_ids, strict=True):
                candidates[idx] = f"{SYNTHETIC_OOV_SKU_PREFIX}{oov_id}"

    payload: dict[str, Any] = {
        "candidate_stock_codes": candidates,
        "country": rng.choices(catalog.countries, weights=catalog.country_weights, k=1)[0],
        "month": rng.choices(range(MIN_MONTH, MAX_MONTH + 1), weights=ONLINE_RETAIL_MONTH_WEIGHTS, k=1)[0],
    }
    if rng.random() >= validated_ratio:
        payload["customer_id"] = rng.choices(catalog.customer_ids, weights=catalog.customer_weights, k=1)[0]
    elif rng.random() >= ANONYMOUS_COLD_START_SPLIT:
        payload["customer_id"] = max(catalog.customer_ids) + rng.randint(1, SYNTHETIC_CUSTOMER_ID_OFFSET_MAX)

    return payload


def check_api_ready(client: httpx.Client) -> None:
    """Verify the Retail Ranker API is reachable and ready to serve traffic.

    Args:
        client: Configured ``httpx.Client`` pointing at the API base URL.

    Raises:
        RuntimeError: If the API is unreachable or returns a non-200 status.
    """
    try:
        response = client.get(READY_ENDPOINT)
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"API is not reachable at {client.base_url}{READY_ENDPOINT}: {exc}. "
            "Start the stack first with `make docker-up` or `make serve`."
        ) from exc

    if response.status_code != HTTP_OK:
        raise RuntimeError(
            f"API readiness check failed at {client.base_url}{READY_ENDPOINT} "
            f"(HTTP {response.status_code}). Ensure models/ artifacts are loaded."
        )


def _compute_percentile(sorted_values: list[float], percentile: float) -> float:
    """Compute the nearest-rank percentile for an already-sorted list of floats."""
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, math.ceil(percentile * len(sorted_values)) - 1))
    return sorted_values[index]


def run_demo_traffic(
    api_url: str = DEFAULT_API_URL,
    *,
    catalog: DemoCatalog,
    duration_seconds: float = DEFAULT_DURATION_SECONDS,
    requests_per_second: float = DEFAULT_REQUESTS_PER_SECOND,
    cold_start_ratio: float = DEFAULT_COLD_START_RATIO,
    min_candidates: int = DEFAULT_MIN_CANDIDATES,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    oov_item_probability: float = DEFAULT_OOV_ITEM_PROBABILITY,
    seed: int | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> DemoSummary:
    """Send paced synthetic ranking requests to the live API for ``duration_seconds``.

    Args:
        api_url: Base URL of the Retail Ranker API (e.g. ``http://localhost:8000``).
        catalog: Weighted customer IDs, countries, and stock codes.
        duration_seconds: How long to generate traffic, in seconds.
        requests_per_second: Target request dispatch rate in requests/second.
        cold_start_ratio: Target fraction of cold-start requests in ``[0.0, 1.0]``.
        min_candidates: Minimum candidate pool size per request.
        max_candidates: Maximum candidate pool size per request.
        oov_item_probability: Probability of injecting a synthetic unseen SKU.
        seed: Optional random seed for reproducible traffic sequences.
        timeout_seconds: Per-request HTTP timeout in seconds.
        client: Optional pre-configured ``httpx.Client`` (primarily for tests).
        clock: Monotonic clock callable for pacing and latency timing.
        sleep_fn: Sleep callable used between paced requests.

    Returns:
        ``DemoSummary`` containing request counts, model split, and latency stats.

    Raises:
        ValueError: If URL or numeric parameters are invalid.
        RuntimeError: If the initial ``GET /ready`` probe fails.
    """
    stripped_url = api_url.strip().rstrip("/")
    if not stripped_url:
        raise ValueError("api_url must not be empty.")

    validated_duration = _validate_positive_finite(duration_seconds, "duration_seconds")
    validated_rate = _validate_positive_finite(requests_per_second, "requests_per_second")
    validated_ratio = _validate_ratio(cold_start_ratio, "cold_start_ratio")
    validated_oov_prob = _validate_ratio(oov_item_probability, "oov_item_probability")
    validated_min = _validate_positive_int(min_candidates, "min_candidates")
    validated_max = _validate_positive_int(max_candidates, "max_candidates")
    if validated_max < validated_min:
        raise ValueError(f"max_candidates ({validated_max}) must be >= min_candidates ({validated_min})")
    validated_timeout = _validate_positive_finite(timeout_seconds, "timeout_seconds")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")

    rng = random.Random(seed)
    interval_seconds = 1.0 / validated_rate

    client_cm = (
        contextlib.nullcontext(client)
        if client is not None
        else httpx.Client(base_url=stripped_url, timeout=validated_timeout)
    )

    total_requests = 0
    succeeded_requests = 0
    failed_requests = 0
    dcn_requests = 0
    popularity_requests = 0
    latencies_ms: list[float] = []

    with client_cm as active_client:
        check_api_ready(active_client)

        start_time = clock()
        deadline = start_time + validated_duration

        try:
            while clock() < deadline:
                payload = build_random_rank_payload(
                    catalog,
                    rng,
                    cold_start_ratio=validated_ratio,
                    min_candidates=validated_min,
                    max_candidates=validated_max,
                    oov_item_probability=validated_oov_prob,
                )
                total_requests += 1
                req_start = clock()
                try:
                    response = active_client.post(RANK_ENDPOINT, json=payload)
                    req_elapsed_ms = (clock() - req_start) * MILLISECONDS_PER_SECOND
                    if response.status_code == HTTP_OK:
                        try:
                            body = response.json()
                        except ValueError:
                            failed_requests += 1
                        else:
                            if not isinstance(body, dict):
                                failed_requests += 1
                            else:
                                succeeded_requests += 1
                                if body.get("model_used") == MODEL_DCN:
                                    dcn_requests += 1
                                else:
                                    popularity_requests += 1
                                latencies_ms.append(req_elapsed_ms)
                    else:
                        failed_requests += 1
                except httpx.HTTPError:
                    failed_requests += 1

                now = clock()
                next_tick = start_time + (total_requests * interval_seconds)
                if now < next_tick and now < deadline:
                    sleep_fn(min(next_tick - now, deadline - now))
        except KeyboardInterrupt:
            pass

        elapsed_seconds = max(0.0, clock() - start_time)

    sorted_latencies = sorted(latencies_ms)
    mean_latency_ms = statistics.fmean(sorted_latencies) if sorted_latencies else 0.0
    p95_latency_ms = _compute_percentile(sorted_latencies, PERCENTILE_95)

    return DemoSummary(
        total_requests=total_requests,
        succeeded_requests=succeeded_requests,
        failed_requests=failed_requests,
        dcn_requests=dcn_requests,
        popularity_requests=popularity_requests,
        elapsed_seconds=elapsed_seconds,
        mean_latency_ms=mean_latency_ms,
        p95_latency_ms=p95_latency_ms,
    )


def format_summary(summary: DemoSummary) -> str:
    """Format a ``DemoSummary`` into a human-readable multi-line report."""
    cold_start_pct = (
        (summary.popularity_requests / summary.succeeded_requests) * 100.0 if summary.succeeded_requests > 0 else 0.0
    )
    lines = [
        "Demo traffic summary:",
        f"  Elapsed:      {summary.elapsed_seconds:.2f}s",
        (
            f"  Requests:     {summary.total_requests} total "
            f"({summary.succeeded_requests} succeeded, {summary.failed_requests} failed)"
        ),
        (
            f"  Model split:  DCN={summary.dcn_requests}, "
            f"Popularity={summary.popularity_requests} ({cold_start_pct:.1f}% cold-start)"
        ),
        f"  Latency (ms): mean={summary.mean_latency_ms:.2f}, p95={summary.p95_latency_ms:.2f}",
    ]
    return "\n".join(lines)


def resolve_demo_settings(args: argparse.Namespace) -> DemoRunSettings:
    """Resolve CLI arguments into concrete ``DemoRunSettings`` for normal or alert mode."""
    if args.trigger_alerts:
        return DemoRunSettings(
            duration_seconds=args.duration,
            requests_per_second=ALERT_DEMO_REQUESTS_PER_SECOND if args.rate is None else args.rate,
            cold_start_ratio=ALERT_DEMO_COLD_START_RATIO if args.cold_start_ratio is None else args.cold_start_ratio,
            min_candidates=ALERT_DEMO_MIN_CANDIDATES,
            max_candidates=ALERT_DEMO_MAX_CANDIDATES,
            oov_item_probability=ALERT_DEMO_OOV_ITEM_PROBABILITY,
        )

    return DemoRunSettings(
        duration_seconds=args.duration,
        requests_per_second=DEFAULT_REQUESTS_PER_SECOND if args.rate is None else args.rate,
        cold_start_ratio=DEFAULT_COLD_START_RATIO if args.cold_start_ratio is None else args.cold_start_ratio,
        min_candidates=DEFAULT_MIN_CANDIDATES,
        max_candidates=DEFAULT_MAX_CANDIDATES,
        oov_item_probability=DEFAULT_OOV_ITEM_PROBABILITY,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``demo_traffic.py``."""
    parser = argparse.ArgumentParser(
        description="Send synthetic Online Retail II-like traffic to populate Grafana and demo alerts.",
    )
    parser.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help=f"Base URL of the Retail Ranker API (default: {DEFAULT_API_URL}).",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(DEFAULT_MODELS_DIR),
        help=f"Directory containing serving artifacts (default: {DEFAULT_MODELS_DIR}).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_SECONDS,
        help=f"Duration in seconds to send traffic (default: {DEFAULT_DURATION_SECONDS:.0f}).",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=None,
        help=(
            f"Target request rate in requests/second "
            f"(default: {DEFAULT_REQUESTS_PER_SECOND:.1f}, or {ALERT_DEMO_REQUESTS_PER_SECOND:.1f} with --trigger-alerts)."
        ),
    )
    parser.add_argument(
        "--cold-start-ratio",
        type=float,
        default=None,
        help=(
            f"Fraction of cold-start requests in [0.0, 1.0] "
            f"(default: {DEFAULT_COLD_START_RATIO:.2f}, or {ALERT_DEMO_COLD_START_RATIO:.2f} with --trigger-alerts)."
        ),
    )
    parser.add_argument(
        "--trigger-alerts",
        action="store_true",
        help=(
            "Burst high-cold-start and high-OOV traffic (85%% cold-start, 25%% per-candidate OOV at 8 req/s) "
            "to fire the HighColdStartFallbackRatio and HighUnknownItemRatio Prometheus alerts."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible traffic.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating synthetic Retail Ranker demo traffic."""
    args = build_parser().parse_args(argv)
    settings = resolve_demo_settings(args)
    try:
        catalog = load_demo_catalog(args.models_dir)
        mode_label = "ALERT-TRIGGER" if args.trigger_alerts else "synthetic Online Retail II"
        print(
            f"Starting {mode_label} demo traffic against {args.api_url} for {settings.duration_seconds:.0f}s "
            f"at {settings.requests_per_second:.1f} req/s "
            f"(cold-start ratio: {settings.cold_start_ratio:.0%}, oov ratio: {settings.oov_item_probability:.0%})..."
        )
        print(f"Open Grafana dashboard: {GRAFANA_DASHBOARD_URL}")
        if args.trigger_alerts:
            print(f"Watch Prometheus alerts: {PROMETHEUS_ALERTS_URL}")
            print(f"Watch Alertmanager UI:   {ALERTMANAGER_URL}")
        summary = run_demo_traffic(
            api_url=args.api_url,
            catalog=catalog,
            duration_seconds=settings.duration_seconds,
            requests_per_second=settings.requests_per_second,
            cold_start_ratio=settings.cold_start_ratio,
            min_candidates=settings.min_candidates,
            max_candidates=settings.max_candidates,
            oov_item_probability=settings.oov_item_probability,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_summary(summary))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
