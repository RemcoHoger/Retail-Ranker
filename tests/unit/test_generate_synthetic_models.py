"""Unit tests for ``scripts/generate_synthetic_models.py``.

Verifies artifact creation, permissions for non-root Docker runtime, and
end-to-end compatibility with ``load_serving_bundle`` and ``rank_candidates``
without touching ``models/``.
"""

import json
import math
from pathlib import Path
import stat

import polars as pl

from retail_ranker.api.serving import load_serving_bundle, rank_candidates
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    GLOBAL_COUNTRY_KEY,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from retail_ranker.models import MODEL_ARTIFACT_FILENAME
from scripts.generate_synthetic_models import (
    DIR_PERMISSIONS,
    FILE_PERMISSIONS,
    NUM_SYNTHETIC_ITEMS,
    SYNTHETIC_COUNTRIES,
    SYNTHETIC_CUSTOMER_IDS,
    generate_synthetic_serving_bundle,
)


def test_generate_synthetic_serving_bundle_creates_loadable_servable_artifacts(tmp_path: Path):
    target_dir = tmp_path / "synthetic_models"

    returned_dir = generate_synthetic_serving_bundle(target_dir, seed=42)

    assert returned_dir == target_dir
    expected_files = (
        MODEL_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        POPULARITY_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    )
    assert stat.S_IMODE(target_dir.stat().st_mode) == DIR_PERMISSIONS
    for filename in expected_files:
        artifact = target_dir / filename
        assert artifact.is_file()
        assert stat.S_IMODE(artifact.stat().st_mode) == FILE_PERMISSIONS

    mappings = json.loads((target_dir / MAPPINGS_ARTIFACT_FILENAME).read_text(encoding="utf-8"))
    assert len(mappings["item_to_idx"]) == NUM_SYNTHETIC_ITEMS
    assert set(mappings["country_to_idx"].keys()) == set(SYNTHETIC_COUNTRIES)

    popularity_df = pl.read_parquet(target_dir / POPULARITY_ARTIFACT_FILENAME)
    assert set(popularity_df["country"].to_list()) == {*SYNTHETIC_COUNTRIES, GLOBAL_COUNTRY_KEY}

    histories_df = pl.read_parquet(target_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
    assert histories_df["customer_id"].to_list() == list(SYNTHETIC_CUSTOMER_IDS)

    bundle = load_serving_bundle(target_dir)
    dcn_result = rank_candidates(
        bundle,
        ["SKU_1", "SKU_2", "SKU_3"],
        customer_id=SYNTHETIC_CUSTOMER_IDS[0],
        country=SYNTHETIC_COUNTRIES[0],
        month=11,
    )
    assert dcn_result.model_used == "dcn"
    assert dcn_result.is_cold_start is False
    assert len(dcn_result.ranked_items) == 3
    assert {code for code, _ in dcn_result.ranked_items} == {"SKU_1", "SKU_2", "SKU_3"}
    dcn_scores = [score for _, score in dcn_result.ranked_items]
    assert all(math.isfinite(score) and 0.0 < score < 1.0 for score in dcn_scores)
    assert dcn_scores == sorted(dcn_scores, reverse=True)

    cold_result = rank_candidates(
        bundle,
        ["SKU_3", "SKU_1", "SKU_2"],
        customer_id=None,
        country=SYNTHETIC_COUNTRIES[0],
    )
    assert cold_result.model_used == "popularity"
    assert cold_result.is_cold_start is True
    assert [code for code, _ in cold_result.ranked_items] == ["SKU_1", "SKU_2", "SKU_3"]
