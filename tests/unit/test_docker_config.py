"""Unit tests validating container build configuration and serving dependency hygiene.

Verifies static invariants across ``requirements-serving.txt``, ``.dockerignore``,
``infra/build/Dockerfile``, and ``infra/docker-compose.yaml`` without requiring a
running Docker daemon so regressions are caught on every ``make test`` run.
"""

from importlib import metadata
import json
from pathlib import Path
import tomllib

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVING_REQUIREMENTS_PATH = REPO_ROOT / "requirements-serving.txt"
DOCKERIGNORE_PATH = REPO_ROOT / ".dockerignore"
DOCKERFILE_PATH = REPO_ROOT / "infra" / "build" / "Dockerfile"
COMPOSE_PATH = REPO_ROOT / "infra" / "docker-compose.yaml"
PROMETHEUS_CONFIG_PATH = REPO_ROOT / "infra" / "telemetry" / "prometheus.yml"
ALERT_RULES_PATH = REPO_ROOT / "infra" / "telemetry" / "alert_rules.yml"
ALERTMANAGER_CONFIG_PATH = REPO_ROOT / "infra" / "telemetry" / "alertmanager.yml"
GRAFANA_DATASOURCE_PATH = REPO_ROOT / "infra" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
GRAFANA_DASHBOARDS_PROV_PATH = REPO_ROOT / "infra" / "grafana" / "provisioning" / "dashboards" / "dashboards.yml"
GRAFANA_DASHBOARD_JSON_PATH = REPO_ROOT / "infra" / "grafana" / "dashboards" / "retail_ranker.json"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "cicd.yml"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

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

    assert any(line.startswith("FROM python:3.11-slim AS builder") for line in lines)
    assert any(line.startswith("FROM python:3.11-slim AS runtime") for line in lines)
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


def test_docker_compose_monitoring_stack_contract():
    compose = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services.keys()) == {"api", "prometheus", "alertmanager", "grafana"}
    assert "mlflow" not in services and "dagster" not in services

    api = services["api"]
    assert api["build"] == {"context": "..", "dockerfile": "infra/build/Dockerfile"}
    assert api["image"] == "retail-ranker-api:latest"
    assert "../models:/app/models:ro" in api["volumes"]
    assert "${API_PORT:-8000}:8000" in api["ports"]
    assert api["environment"]["MODELS_DIR"] == "/app/models"
    assert str(api["environment"]["MAX_CANDIDATES"]) == "500"
    assert str(api["environment"]["TORCH_NUM_THREADS"]) == "2"
    assert "/ready" in " ".join(api["healthcheck"]["test"])
    assert "mem_limit" in api and "cpus" in api

    prometheus = services["prometheus"]
    assert not prometheus["image"].endswith(":latest")
    assert "${PROMETHEUS_PORT:-9090}:9090" in prometheus["ports"]
    assert "./telemetry/prometheus.yml:/etc/prometheus/prometheus.yml:ro" in prometheus["volumes"]
    assert "./telemetry/alert_rules.yml:/etc/prometheus/alert_rules.yml:ro" in prometheus["volumes"]
    assert prometheus["depends_on"]["api"]["condition"] == "service_healthy"
    assert prometheus["depends_on"]["alertmanager"]["condition"] == "service_healthy"
    assert "/-/ready" in " ".join(prometheus["healthcheck"]["test"])

    alertmanager = services["alertmanager"]
    assert not alertmanager["image"].endswith(":latest")
    assert "${ALERTMANAGER_PORT:-9093}:9093" in alertmanager["ports"]
    assert "./telemetry/alertmanager.yml:/etc/alertmanager/alertmanager.yml:ro" in alertmanager["volumes"]
    assert "/-/ready" in " ".join(alertmanager["healthcheck"]["test"])

    grafana = services["grafana"]
    assert not grafana["image"].endswith(":latest")
    assert "${GRAFANA_PORT:-3000}:3000" in grafana["ports"]
    assert "./grafana/provisioning:/etc/grafana/provisioning:ro" in grafana["volumes"]
    assert "./grafana/dashboards:/var/lib/grafana/dashboards:ro" in grafana["volumes"]
    assert grafana["depends_on"]["prometheus"]["condition"] == "service_healthy"
    assert "/api/health" in " ".join(grafana["healthcheck"]["test"])


def test_prometheus_alertmanager_and_alert_rules_configs():
    prom = yaml.safe_load(PROMETHEUS_CONFIG_PATH.read_text(encoding="utf-8"))
    assert prom["global"]["scrape_interval"] == "5s"
    assert prom["global"]["evaluation_interval"] == "5s"
    assert "/etc/prometheus/alert_rules.yml" in prom["rule_files"]
    assert prom["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"] == ["alertmanager:9093"]
    scrape = prom["scrape_configs"][0]
    assert scrape["job_name"] == "retail-ranker-api"
    assert scrape["metrics_path"] == "/metrics"
    assert scrape["static_configs"][0]["targets"] == ["api:8000"]

    rules_doc = yaml.safe_load(ALERT_RULES_PATH.read_text(encoding="utf-8"))
    rules = rules_doc["groups"][0]["rules"]
    cold_rule = next(r for r in rules if r["alert"] == "HighColdStartFallbackRatio")
    assert cold_rule["for"] == "15s"
    cold_expr = " ".join(cold_rule["expr"].split())
    assert 'sum(rate(rank_requests_total{is_cold_start="true"}[5m]))' in cold_expr
    assert "clamp_min" in cold_expr
    assert ">= 5" in cold_expr

    down_rule = next(r for r in rules if r["alert"] == "RetailRankerAPIDown")
    assert down_rule["for"] == "15s"
    assert down_rule["labels"]["severity"] == "critical"
    assert 'up{job="retail-ranker-api"} == 0' in down_rule["expr"]

    err_rule = next(r for r in rules if r["alert"] == "HighAPIErrorRate")
    assert err_rule["for"] == "30s"
    assert err_rule["labels"]["severity"] == "critical"
    err_expr = " ".join(err_rule["expr"].split())
    assert 'handler="/v1/rank"' in err_expr
    assert 'status="5xx"' in err_expr
    assert "clamp_min" in err_expr

    am = yaml.safe_load(ALERTMANAGER_CONFIG_PATH.read_text(encoding="utf-8"))
    assert am["route"]["receiver"] == "null"
    assert any(rec["name"] == "null" for rec in am["receivers"])


def test_grafana_provisioning_and_dashboard_json():
    ds = yaml.safe_load(GRAFANA_DATASOURCE_PATH.read_text(encoding="utf-8"))
    prom_ds = ds["datasources"][0]
    assert prom_ds["uid"] == "prometheus"
    assert prom_ds["type"] == "prometheus"
    assert prom_ds["url"] == "http://prometheus:9090"
    assert prom_ds["isDefault"] is True

    prov = yaml.safe_load(GRAFANA_DASHBOARDS_PROV_PATH.read_text(encoding="utf-8"))
    assert prov["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"

    dashboard = json.loads(GRAFANA_DASHBOARD_JSON_PATH.read_text(encoding="utf-8"))
    assert dashboard["uid"] == "retail-ranker-overview"
    panels = dashboard["panels"]
    assert len(panels) == 6
    assert len({panel["id"] for panel in panels}) == 6
    for panel in panels:
        assert panel["datasource"]["uid"] == "prometheus"
    exprs = [target["expr"] for panel in panels for target in panel["targets"]]
    assert any(
        'handler="/v1/rank"' in expr and "http_requests_total" in expr and "by (status)" in expr for expr in exprs
    )
    assert any(
        'handler="/v1/rank"' in expr and "http_request_duration_seconds_bucket" in expr and "0.95" in expr
        for expr in exprs
    )
    assert any(
        'handler="/v1/rank"' in expr and "http_request_duration_seconds_bucket" in expr and "0.50" in expr
        for expr in exprs
    )
    assert any("rank_requests_total" in expr and "clamp_min" in expr for expr in exprs)
    assert any(
        "sum by (model_used)" in expr and "predicted_score_sum" in expr and "predicted_score_count" in expr
        for expr in exprs
    )
    assert any('process_resident_memory_bytes{job="retail-ranker-api"}' in expr for expr in exprs)
    assert any('process_cpu_seconds_total{job="retail-ranker-api"}' in expr for expr in exprs)


def test_github_actions_ci_cd_workflow_contract():
    assert not (REPO_ROOT / ".github" / "workflows" / "ci.yml").exists()
    workflow = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert workflow["permissions"] == {"contents": "read"}

    jobs = workflow["jobs"]
    assert set(jobs.keys()) == {"lint-and-test", "docker-verify", "publish-image"}

    lint_test = jobs["lint-and-test"]
    lint_cmd = "\n".join(step.get("run", "") for step in lint_test["steps"])
    assert "ruff check" in lint_cmd
    assert "ruff format --check" in lint_cmd
    assert "--fail-under=95" in lint_cmd

    docker_verify = jobs["docker-verify"]
    assert docker_verify["needs"] == "lint-and-test"
    docker_cmd = "\n".join(step.get("run", "") for step in docker_verify["steps"])
    assert "python -m scripts.generate_synthetic_models" in docker_cmd
    assert "pytest -v -m docker tests/integration/test_docker_container.py" in docker_cmd
    assert "docker compose -f infra/docker-compose.yaml up -d --wait --no-build" in docker_cmd
    assert "pytest -v -m live tests/integration/test_monitoring_stack.py" in docker_cmd
    assert "docker compose -f infra/docker-compose.yaml down" in docker_cmd

    publish = jobs["publish-image"]
    assert publish["needs"] == "docker-verify"
    assert publish["permissions"] == {"contents": "read", "packages": "write"}
    assert "refs/heads/main" in publish["if"]
    assert any(step.get("with", {}).get("registry") == "ghcr.io" for step in publish["steps"])

    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    assert "." in pyproject["tool"]["pytest"]["ini_options"]["pythonpath"]
    assert "configs" in pyproject["tool"]["coverage"]["run"]["source"]


def test_makefile_phony_targets_match_defined_rules():
    makefile_lines = (REPO_ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    phony_targets: set[str] = set()
    defined_targets: set[str] = set()
    for line in makefile_lines:
        stripped = line.strip()
        if stripped.startswith(".PHONY:"):
            phony_targets.update(stripped.split(":", maxsplit=1)[1].split())
        elif ":" in line and not line.startswith(("\t", " ", "#", ".")) and "?=" not in line:
            defined_targets.add(line.split(":", maxsplit=1)[0].strip())

    assert {"docker-build", "docker-up", "docker-down"}.issubset(phony_targets)
    assert phony_targets.issubset(defined_targets)
