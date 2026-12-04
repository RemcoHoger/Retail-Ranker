"""Dagster Definitions entry point for the ``retail_ranker`` infrastructure."""

from dagster import Definitions, FilesystemIOManager

from infra.dagster.assets import (
    cleaned_transactions,
    evaluation_metrics,
    ranking_features,
    trained_ranker,
)

defs = Definitions(
    assets=[cleaned_transactions, ranking_features, trained_ranker, evaluation_metrics],
    resources={"io_manager": FilesystemIOManager()},
)
