"""Unit tests for ``scripts/generate_synthetic_models.py``.

Verifies artifact creation, permissions for non-root Docker runtime, seed
determinism, end-to-end compatibility with ``load_serving_bundle`` and
``rank_candidates``, input validation, and CLI execution without touching ``models/``.
"""

import json
from pathlib import Path
import stat

import polars as pl
import pytest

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
    main,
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
    assert [code for code, _ in dcn_result.ranked_items]

    cold_result = rank_candidates(
        bundle,
        ["SKU_3", "SKU_1", "SKU_2"],
        customer_id=None,
        country=SYNTHETIC_COUNTRIES[0],
    )
    assert cold_result.model_used == "popularity"
    assert cold_result.is_cold_start is True
    assert [code for code, _ in cold_result.ranked_items] == ["SKU_1", "SKU_2", "SKU_3"]


def test_generate_synthetic_serving_bundle_is_deterministic_for_same_seed(tmp_path: Path):
    bundle_a = generate_synthetic_serving_bundle(tmp_path / "run_a", seed=123)
    bundle_b = generate_synthetic_serving_bundle(tmp_path / "run_b", seed=123)

    assert (bundle_a / MODEL_ARTIFACT_FILENAME).read_bytes() == (bundle_b / MODEL_ARTIFACT_FILENAME).read_bytes()


def test_generate_synthetic_serving_bundle_rejects_invalid_inputs(tmp_path: Path):
    for blank_dir in ("", "   ", Path("   ")):
        with pytest.raises(ValueError, match="output_dir must not be empty"):
            generate_synthetic_serving_bundle(blank_dir)

    with pytest.raises(ValueError, match="output_dir must not be empty"):
        main(["--output-dir", ""])

    existing_file = tmp_path / "not_a_dir.txt"
    existing_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        generate_synthetic_serving_bundle(existing_file)

    with pytest.raises(ValueError, match="non-negative integer"):
        generate_synthetic_serving_bundle(tmp_path / "m1", seed=-1)

    with pytest.raises(ValueError, match="non-negative integer"):
        generate_synthetic_serving_bundle(tmp_path / "m2", seed=True)


def test_main_generates_bundle_and_prints_confirmation(tmp_path: Path, capsys):
    cli_dir = tmp_path / "cli_models"

    exit_code = main(["--output-dir", str(cli_dir), "--seed", "7"])

    assert exit_code == 0
    assert (cli_dir / MODEL_ARTIFACT_FILENAME).is_file()
    assert f"Generated synthetic serving bundle in {cli_dir}" in capsys.readouterr().out
