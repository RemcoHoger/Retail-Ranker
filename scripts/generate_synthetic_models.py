"""Generate a lightweight synthetic serving bundle for CI and local container tests.

Creates the four artifacts required by ``retail_ranker.api.serving.load_serving_bundle``
(``dcn_model.pt``, ``mappings.json``, ``popularity_scores.parquet``, and
``customer_histories.parquet``) with readable permissions (``0755`` directory,
``0644`` files) for non-root Docker ``appuser``.

Examples:
    python -m scripts.generate_synthetic_models
    python -m scripts.generate_synthetic_models --output-dir models --seed 42

Dependencies:
    - ``polars`` and ``torch``
    - ``configs.configs.PathsConfig``
    - ``retail_ranker.features`` and ``retail_ranker.models``
"""

import argparse
import json
import os
from pathlib import Path

import polars as pl
import torch

from configs.configs import PathsConfig, run_config
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    GLOBAL_COUNTRY_KEY,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from retail_ranker.models import MODEL_ARTIFACT_FILENAME, DCNConfig, DCNRanker, save_model_artifact

DEFAULT_OUTPUT_DIR = Path(PathsConfig.models_dir)
DEFAULT_SEED = run_config.default_random_seed
NUM_SYNTHETIC_ITEMS = 6
SYNTHETIC_COUNTRIES = ("United Kingdom", "France")
SYNTHETIC_CUSTOMER_IDS = (1001, 1002)
SYNTHETIC_CUSTOMER_HISTORIES = ((1, 2, 3), (4, 5))
DIR_PERMISSIONS = 0o755
FILE_PERMISSIONS = 0o644


def generate_synthetic_serving_bundle(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Write a deterministic synthetic serving bundle to ``output_dir``.

    Args:
        output_dir: Destination directory where the serving artifacts are written.
            Created automatically if it does not exist.
        seed: Non-negative PyTorch random seed for reproducible initial weights.

    Returns:
        Path to the directory containing the generated serving bundle.

    Raises:
        ValueError: If ``output_dir`` is blank or points to an existing non-directory,
            or if ``seed`` is not a non-negative integer.
    """
    if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
        raise ValueError("output_dir must not be empty.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    models_dir = Path(output_dir)
    if models_dir.exists() and not models_dir.is_dir():
        raise ValueError(f"output_dir exists and is not a directory: {models_dir}")

    models_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = DCNRanker(DCNConfig(num_items=NUM_SYNTHETIC_ITEMS, num_countries=len(SYNTHETIC_COUNTRIES)))

    model_path = models_dir / MODEL_ARTIFACT_FILENAME
    save_model_artifact(model, model_path)

    mappings_path = models_dir / MAPPINGS_ARTIFACT_FILENAME
    mappings = {
        "item_to_idx": {f"SKU_{idx}": idx for idx in range(1, NUM_SYNTHETIC_ITEMS + 1)},
        "country_to_idx": {country: idx for idx, country in enumerate(SYNTHETIC_COUNTRIES, start=1)},
    }
    mappings_path.write_text(json.dumps(mappings), encoding="utf-8")

    popularity_path = models_dir / POPULARITY_ARTIFACT_FILENAME
    popularity_rows = [
        {"country": country, "stock_code": f"SKU_{idx}", "popularity_score": round(1.0 / idx, 4)}
        for country in (*SYNTHETIC_COUNTRIES, GLOBAL_COUNTRY_KEY)
        for idx in range(1, NUM_SYNTHETIC_ITEMS + 1)
    ]
    pl.DataFrame(popularity_rows).write_parquet(popularity_path)

    histories_path = models_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME
    pl.DataFrame(
        {
            "customer_id": pl.Series(list(SYNTHETIC_CUSTOMER_IDS), dtype=pl.Int64),
            "history_item_indices": pl.Series(
                [list(hist) for hist in SYNTHETIC_CUSTOMER_HISTORIES], dtype=pl.List(pl.Int64)
            ),
        }
    ).write_parquet(histories_path)

    os.chmod(models_dir, DIR_PERMISSIONS)
    for artifact_path in (model_path, mappings_path, popularity_path, histories_path):
        os.chmod(artifact_path, FILE_PERMISSIONS)

    return models_dir


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``generate_synthetic_models.py``."""
    parser = argparse.ArgumentParser(description="Generate a synthetic serving bundle for container and CI tests.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory in which to write serving artifacts (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for deterministic DCN weights (default: {DEFAULT_SEED}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate synthetic serving artifacts."""
    args = build_parser().parse_args(argv)
    models_dir = generate_synthetic_serving_bundle(args.output_dir, seed=args.seed)
    print(f"Generated synthetic serving bundle in {models_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
