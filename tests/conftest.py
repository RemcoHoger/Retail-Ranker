"""Shared pytest fixtures for PySpark and isolated local MLflow testing.

Provides reusable fixtures for creating a local SparkSession, isolating MLflow
tracking state to per-test temporary directories, and building minimal valid
transaction datasets.
"""

import logging
import os

import mlflow
import pytest
from pyspark.sql import DataFrame, SparkSession


@pytest.fixture(scope="session", autouse=True)
def cleanup_spark_session():
    """Stop any active PySpark session cleanly before pytest closes capture streams.

    Yields control to the test session and, on teardown, stops the active
    SparkSession while silencing py4j shutdown log messages that would otherwise
    be emitted during interpreter garbage collection onto closed pytest capture
    streams configured by Airflow's logging setup.
    """
    yield
    logging.getLogger("py4j").setLevel(logging.ERROR)
    active_session = SparkSession.getActiveSession()
    if active_session is not None:
        active_session.stop()


@pytest.fixture
def spark_fixture() -> SparkSession:
    """Provide a local PySpark session for unit and integration tests."""
    spark = SparkSession.builder.master("local[2]").getOrCreate()
    yield spark


@pytest.fixture
def local_mlflow_tracking_uri(tmp_path, monkeypatch) -> str:
    """Configure an isolated file-backed MLflow tracking URI per test."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    previous_env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    previous_uri = mlflow.get_tracking_uri()
    tracking_uri = (tmp_path / "mlruns").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    try:
        yield tracking_uri
    finally:
        while mlflow.active_run() is not None:
            mlflow.end_run()
        mlflow.set_tracking_uri(previous_uri)
        if previous_env_uri is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = previous_env_uri


@pytest.fixture
def sample_transactions_df(spark_fixture: SparkSession) -> DataFrame:
    """Return a minimal valid multi-category, multi-payment-type dataset."""
    return spark_fixture.createDataFrame(
        [
            {"category": "food", "payment_type": "1", "amount": 10.0},
            {"category": "food", "payment_type": "2", "amount": 20.0},
            {"category": "food", "payment_type": "1", "amount": 30.0},
            {"category": "shop", "payment_type": "2", "amount": 100.0},
            {"category": "shop", "payment_type": "1", "amount": 200.0},
        ]
    )
