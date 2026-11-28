"""Pydantic v2 request and response schemas for the retail-ranker FastAPI service.

Defines strict input contracts (``extra="forbid"``) and typed response payloads
for candidate ranking, liveness, and readiness endpoints.

Dependencies:
    - pydantic (v2 BaseModel, ConfigDict, Field, StrictInt, field_validator)
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

STRATEGY_AUTO = "auto"
STRATEGY_DCN = "dcn"
STRATEGY_POPULARITY = "popularity"

ModelUsed = Literal["dcn", "popularity"]
RankingStrategy = Literal["auto", "dcn", "popularity"]


class RankRequest(BaseModel):
    """Input payload for ``POST /v1/rank`` candidate reranking.

    Attributes:
        candidate_stock_codes: Non-empty sequence of candidate item stock codes
            to score and sort. Whitespace is trimmed and duplicate codes are
            deduplicated while preserving first-seen order.
        customer_id: Optional integer customer ID. When omitted or absent from
            the customer history store, ``"auto"`` strategy routes to cold-start
            popularity fallback.
        country: Optional customer country string. Blank strings normalize to
            ``None``.
        month: Optional calendar month (1..12). When omitted, maps to
            ``PAD_UNK_IDX`` (0) at inference time.
        top_k: Optional positive cutoff limiting the number of returned items.
        strategy: Ranking routing policy: ``"auto"`` (default), ``"dcn"``, or
            ``"popularity"``.
    """

    model_config = ConfigDict(extra="forbid")

    candidate_stock_codes: list[str]
    customer_id: StrictInt | None = None
    country: str | None = None
    month: StrictInt | None = Field(default=None, ge=1, le=12)
    top_k: StrictInt | None = Field(default=None, ge=1)
    strategy: RankingStrategy = STRATEGY_AUTO

    @field_validator("candidate_stock_codes")
    @classmethod
    def _validate_and_deduplicate_candidates(cls, value: list[str]) -> list[str]:
        """Ensure candidates are non-empty, non-blank strings and deduplicate preserving order."""
        if not value:
            raise ValueError("candidate_stock_codes must contain at least one stock code")
        cleaned: list[str] = []
        for raw_code in value:
            stripped = raw_code.strip()
            if not stripped:
                raise ValueError("candidate_stock_codes must not contain blank stock codes")
            cleaned.append(stripped)
        return list(dict.fromkeys(cleaned))

    @field_validator("country")
    @classmethod
    def _normalize_country(cls, value: str | None) -> str | None:
        """Trim outer whitespace on country and normalize empty strings to None."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None


class RankedItem(BaseModel):
    """Single ranked candidate entry returned in ``RankResponse``."""

    stock_code: str
    score: float
    rank: int


class RankResponse(BaseModel):
    """Response payload returned by ``POST /v1/rank``."""

    items: list[RankedItem]
    model_used: ModelUsed
    is_cold_start: bool
    num_candidates: int
    num_unknown_candidates: int
    latency_ms: float


class HealthResponse(BaseModel):
    """Liveness probe response returned by ``GET /health``."""

    status: Literal["ok"] = "ok"


class ReadinessResponse(BaseModel):
    """Readiness probe response returned by ``GET /ready``."""

    status: Literal["ready"] = "ready"
