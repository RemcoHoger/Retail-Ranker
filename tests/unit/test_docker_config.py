"""Unit tests validating container build configuration and serving dependency hygiene.

Verifies static invariants across ``requirements-serving.txt``, ``.dockerignore``,
and ``infra/build/Dockerfile`` without requiring a running Docker daemon so
regressions are caught on every ``make test`` run.
"""

from importlib import metadata
import json
from pathlib import Path
import re

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVING_REQUIREMENTS_PATH = REPO_ROOT / "requirements-serving.txt"
DOCKERIGNORE_PATH = REPO_ROOT / ".dockerignore"
DOCKERFILE_PATH = REPO_ROOT / "infra" / "build" / "Dockerfile"

EXPECTED_SERVING_PACKAGES = frozenset(
    {
        "fastapi",
        "numpy",
        "polars",
        "prometheus-client",
        "prometheus-fastapi-instrumentator",
        "pydantic",
        "starlette",
        "torch",
        "uvicorn",
    }
)
FORBIDDEN_TRAINING_PACKAGES = frozenset(
    {
        "airflow",
        "apache-airflow",
        "dagster",
        "flask",
        "matplotlib",
        "mlflow",
        "pyspark",
        "pytest",
        "scikit-learn",
    }
)


def _parse_pinned_requirements(path: Path) -> tuple[list[str], dict[str, str]]:
    """Parse ``--extra-index-url`` flags and ``pkg==version`` pins from a requirements file."""
    index_urls: list[str] = []
    pins: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--extra-index-url"):
            index_urls.append(line.split(maxsplit=1)[1])
            continue
        assert "==" in line, f"Serving dependency must be pinned with ==: {line}"
        pkg, version = line.split("==", maxsplit=1)
        pins[pkg.strip().lower()] = version.strip()
    return index_urls, pins


def test_requirements_serving_pins_runtime_deps_and_excludes_training_deps():
    index_urls, pins = _parse_pinned_requirements(SERVING_REQUIREMENTS_PATH)

    assert "https://download.pytorch.org/whl/cpu" in index_urls
    assert set(pins.keys()) == EXPECTED_SERVING_PACKAGES
    assert pins["torch"].endswith("+cpu")
    assert set(pins.keys()).isdisjoint(FORBIDDEN_TRAINING_PACKAGES)

    for pkg, pinned_version in pins.items():
        assert metadata.version(pkg) == pinned_version, (
            f"Serving pin drift for {pkg}: requirements-serving.txt has {pinned_version}, "
            f"active environment has {metadata.version(pkg)}"
        )


def test_dockerignore_excludes_data_models_tests_and_caches():
    entries = {
        line.strip()
        for line in DOCKERIGNORE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required_exclusions = {
        ".git",
        "venv",
        "data/",
        "models/",
        "mlruns/",
        "tests/",
        "src/legacy/",
        "requirements.txt",
    }
    missing = required_exclusions - entries
    assert not missing, f".dockerignore is missing required exclusions: {sorted(missing)}"


def test_dockerfile_enforces_multistage_non_root_healthcheck_and_exec_cmd():
    content = DOCKERFILE_PATH.read_text(encoding="utf-8")
    # Collapse Dockerfile line continuations so HEALTHCHECK's CMD is not counted as a standalone CMD instruction.
    logical_content = content.replace("\\\n", " ")
    lines = [line.strip() for line in logical_content.splitlines() if line.strip() and not line.strip().startswith("#")]

    builder_matches = [m for line in lines if (m := re.match(r"^FROM python:(\d+\.\d+)-slim AS builder$", line))]
    runtime_matches = [m for line in lines if (m := re.match(r"^FROM python:(\d+\.\d+)-slim AS runtime$", line))]
    assert len(builder_matches) == 1
    assert len(runtime_matches) == 1
    assert builder_matches[0].group(1) == runtime_matches[0].group(1)
    assert any("COPY --from=builder /opt/venv /opt/venv" in line for line in lines)
    assert any("configs ./configs" in line for line in lines)
    assert 'PYTHONPATH="/app"' in content
    assert 'MODELS_DIR="/app/models"' in content
    assert "USER appuser" in lines
    assert any(line.startswith("HEALTHCHECK") and "/ready" in line for line in lines)

    cmd_lines = [line for line in lines if line.startswith("CMD ")]
    assert len(cmd_lines) == 1
    cmd_args = json.loads(cmd_lines[0][len("CMD ") :])
    assert cmd_args[:4] == ["uvicorn", "retail_ranker.api.app:create_app", "--factory", "--host"]
    assert "--workers" not in cmd_args


def test_alert_rules_include_promotion_demotion_warning():
    alert_rules_path = REPO_ROOT / "infra" / "telemetry" / "alert_rules.yml"
    rules_doc = yaml.safe_load(alert_rules_path.read_text(encoding="utf-8"))
    rules = rules_doc["groups"][0]["rules"]

    demoted_rule = next(r for r in rules if r["alert"] == "DCNModelDemotedToPopularity")
    assert demoted_rule["for"] == "15s"
    assert demoted_rule["labels"]["severity"] == "warning"
    assert 'serving_dcn_promoted{job="retail-ranker-api"} == 0' in demoted_rule["expr"]

    unknown_rule = next(r for r in rules if r["alert"] == "HighUnknownItemRatio")
    assert unknown_rule["for"] == "15s"
    assert unknown_rule["labels"]["severity"] == "warning"
    unknown_expr = " ".join(unknown_rule["expr"].split())
    assert 'rank_candidates_total{status="unknown"}' in unknown_expr
    assert "clamp_min" in unknown_expr
