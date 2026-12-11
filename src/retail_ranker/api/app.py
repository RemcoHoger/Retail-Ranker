"""FastAPI application factory, lifecycle startup, endpoints, and Prometheus metrics.

Exposes:
    - ``GET /health``: Liveness probe.
    - ``GET /ready``: Readiness probe (503 until serving bundle is loaded).
    - ``POST /v1/rank``: Synchronous threadpool-backed candidate reranking.
    - ``GET /metrics``: Prometheus HTTP + custom ML inference metrics.

Dependencies:
    - fastapi, prometheus_client, prometheus_fastapi_instrumentator, torch
    - configs.configs.APIConfig
    - retail_ranker.api.schemas, retail_ranker.api.serving
"""

from contextlib import asynccontextmanager
import time

from fastapi import Depends, FastAPI, HTTPException, Request, status
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
import torch

from configs.configs import APIConfig
from retail_ranker.api.schemas import (
    HealthResponse,
    RankedItem,
    RankRequest,
    RankResponse,
    ReadinessResponse,
)
from retail_ranker.api.serving import ServingBundle, load_serving_bundle, rank_candidates

# Use custom Prometheus histogram buckets since standard buckets are too coarse for our predicted score distribution (0.0-1.0).
PREDICTED_SCORE_BUCKETS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)

RANK_REQUESTS_TOTAL = Counter(
    "rank_requests_total",
    "Total number of candidate ranking requests served.",
    labelnames=("model_used", "is_cold_start"),
)
# Pre-initialize all label series to 0.0 so rate() captures the very first request after startup.
for _model_used in ("dcn", "popularity"):
    for _is_cold_start in ("true", "false"):
        RANK_REQUESTS_TOTAL.labels(model_used=_model_used, is_cold_start=_is_cold_start)

PREDICTED_SCORE = Histogram(
    "predicted_score",
    "Distribution of predicted candidate scores by serving model.",
    labelnames=("model_used",),
    buckets=PREDICTED_SCORE_BUCKETS,
)

SERVING_DCN_PROMOTED = Gauge(
    "serving_dcn_promoted",
    "1 when DCN passed the offline promotion gate for auto mode, 0 when demoted to Popularity.",
)

RANK_CANDIDATES_TOTAL = Counter(
    "rank_candidates_total",
    "Total number of candidate items scored, split by catalog membership.",
    labelnames=("status",),
)
for _candidate_status in ("known", "unknown"):
    RANK_CANDIDATES_TOTAL.labels(status=_candidate_status)


def _get_bundle(request: Request) -> ServingBundle:
    """Retrieve the warmed ``ServingBundle`` from app state or fail with 503."""
    bundle: ServingBundle | None = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Serving bundle is not loaded.",
        )
    return bundle


def create_app(config: APIConfig | None = None, *, warm_cache: bool = True) -> FastAPI:
    """Create and configure the FastAPI candidate-ranking application.

    Args:
        config: Optional ``APIConfig``. Defaults to ``APIConfig.from_env()``.
        warm_cache: When ``True`` (default), loads the immutable
            ``ServingBundle`` during FastAPI lifespan startup.

    Returns:
        Configured ``FastAPI`` application instance.
    """
    api_config = config or APIConfig.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if api_config.torch_num_threads is not None:
            torch.set_num_threads(api_config.torch_num_threads)
        if warm_cache:
            bundle = load_serving_bundle(api_config.artifacts_dir)
            application.state.bundle = bundle
            SERVING_DCN_PROMOTED.set(1.0 if bundle.dcn_promoted else 0.0)
        yield
        application.state.bundle = None

    app = FastAPI(title="Retail Ranker API", version="0.1.0", lifespan=lifespan)
    app.state.bundle = None

    Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)

    @app.get("/health", response_model=HealthResponse, tags=["probes"])
    def health() -> HealthResponse:
        """Liveness probe confirming the API process is responsive."""
        return HealthResponse()

    @app.get("/ready", response_model=ReadinessResponse, tags=["probes"])
    def ready(_bundle: ServingBundle = Depends(_get_bundle)) -> ReadinessResponse:
        """Readiness probe confirming the serving bundle is loaded in memory."""
        return ReadinessResponse()

    @app.post("/v1/rank", response_model=RankResponse, tags=["ranking"])
    def rank(payload: RankRequest, bundle: ServingBundle = Depends(_get_bundle)) -> RankResponse:
        """Score and rank candidate stock codes for a customer context."""
        if len(payload.candidate_stock_codes) > api_config.max_candidates:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"candidate_stock_codes exceeds max_candidates ({api_config.max_candidates}).",
            )

        start = time.perf_counter()
        result = rank_candidates(
            bundle,
            payload.candidate_stock_codes,
            customer_id=payload.customer_id,
            country=payload.country,
            month=payload.month,
            top_k=payload.top_k,
            strategy=payload.strategy,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        RANK_REQUESTS_TOTAL.labels(
            model_used=result.model_used,
            is_cold_start=str(result.is_cold_start).lower(),
        ).inc()
        RANK_CANDIDATES_TOTAL.labels(status="known").inc(result.num_candidates - result.num_unknown_candidates)
        RANK_CANDIDATES_TOTAL.labels(status="unknown").inc(result.num_unknown_candidates)
        score_histogram = PREDICTED_SCORE.labels(model_used=result.model_used)
        for _, score in result.ranked_items:
            score_histogram.observe(score)

        return RankResponse(
            items=[
                RankedItem(stock_code=stock_code, score=score, rank=idx)
                for idx, (stock_code, score) in enumerate(result.ranked_items, start=1)
            ],
            model_used=result.model_used,
            is_cold_start=result.is_cold_start,
            num_candidates=result.num_candidates,
            num_unknown_candidates=result.num_unknown_candidates,
            latency_ms=latency_ms,
        )

    return app
