"""Live Docker container integration tests for ``retail-ranker-api:latest``.

Covers:
  - Compose configuration validity, image non-root user, empty unmounted
    ``/app/models``, absence of training deps, and fail-fast startup.
  - Runtime env-var overrides (``MAX_CANDIDATES``, ``TORCH_NUM_THREADS``),
    read-only ``/app/models:ro`` enforcement, and clean ``SIGTERM`` shutdown
    (exit code 0, no ``SIGKILL`` fallback).
  - Concurrent ranking + health probes under explicit container CPU/memory
    limits (``1g``, ``2.0`` CPUs) with single-worker Prometheus metric accuracy.
  - Zero-rebuild artifact refresh by swapping mounted artifacts and
    restarting the container.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time

import httpx
import polars as pl
import pytest
import torch

from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    GLOBAL_COUNTRY_KEY,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from retail_ranker.models import (
    MODEL_ARTIFACT_FILENAME,
    DCNConfig,
    DCNRanker,
    save_model_artifact,
)
from scripts.generate_synthetic_models import generate_synthetic_serving_bundle

pytestmark = pytest.mark.docker

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PATH = REPO_ROOT / "infra" / "docker-compose.yaml"
IMAGE_NAME = "retail-ranker-api:latest"


def _run_cmd(args: list[str], *, check: bool = True, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    """Run a host CLI command capturing UTF-8 stdout/stderr."""
    return subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, check=check, timeout=timeout)


@pytest.fixture(scope="session", autouse=True)
def _require_docker_image() -> None:
    """Skip live container tests cleanly if Docker daemon or built image is unavailable."""
    if shutil.which("docker") is None:
        pytest.skip("docker CLI is not available in this environment")
    info = _run_cmd(["docker", "info"], check=False, timeout=10.0)
    if info.returncode != 0:
        pytest.skip(f"Docker daemon is not reachable: {info.stderr.strip()}")
    inspect = _run_cmd(["docker", "image", "inspect", IMAGE_NAME], check=False, timeout=10.0)
    if inspect.returncode != 0:
        pytest.skip(f"Docker image {IMAGE_NAME} is not built (run `make docker-build`)")


@pytest.fixture
def docker_bundle_dir() -> Iterator[Path]:
    """Provide a temporary mountable directory under ``.pytest_cache`` for Snap Docker compatibility.

    Snap-confined Docker daemons isolate host ``/tmp`` and restrict bind mounts to
    ``$HOME`` paths with readable traversal permissions for non-root ``appuser``.
    """
    cache_root = REPO_ROOT / ".pytest_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.chmod(cache_root, 0o755)
    with tempfile.TemporaryDirectory(dir=cache_root, prefix="docker_bundle_") as tmp_dir:
        bundle_path = Path(tmp_dir)
        os.chmod(bundle_path, 0o755)
        yield bundle_path


def _allocate_free_port() -> int:
    """Bind an ephemeral localhost TCP port so container tests never collide with port 8000."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_readable_bundle(
    bundle_dir: Path,
    *,
    popularity_scores: dict[str, float] | None = None,
) -> Path:
    """Write a minimal serving bundle readable by non-root container ``appuser``."""
    scores = popularity_scores or {"SKU_A": 1.0, "SKU_B": 0.4}
    bundle_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    model = DCNRanker(
        DCNConfig(
            num_items=2,
            num_countries=1,
            item_emb_dim=4,
            country_emb_dim=2,
            month_emb_dim=2,
            num_cross_layers=1,
            mlp_hidden_dims=(4,),
            dropout=0.0,
        )
    )
    save_model_artifact(model, bundle_dir / MODEL_ARTIFACT_FILENAME)
    (bundle_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(
        json.dumps({"item_to_idx": {"SKU_A": 1, "SKU_B": 2}, "country_to_idx": {"United Kingdom": 1}}),
        encoding="utf-8",
    )

    rows = [
        {"country": country, "stock_code": code, "popularity_score": float(score)}
        for country in ("United Kingdom", GLOBAL_COUNTRY_KEY)
        for code, score in scores.items()
    ]
    pl.DataFrame(rows).write_parquet(bundle_dir / POPULARITY_ARTIFACT_FILENAME)
    pl.DataFrame(
        {
            "customer_id": pl.Series([100], dtype=pl.Int64),
            "history_item_indices": pl.Series([[1, 2]], dtype=pl.List(pl.Int64)),
        }
    ).write_parquet(bundle_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)

    os.chmod(bundle_dir, 0o755)
    for file_path in bundle_dir.iterdir():
        os.chmod(file_path, 0o644)
    return bundle_dir


def _wait_for_healthy(container_id: str, port: int, timeout: float = 25.0) -> None:
    """Wait until Docker's built-in HEALTHCHECK reports ``healthy`` and ``/ready`` returns 200."""
    deadline = time.monotonic() + timeout
    last_status = "unknown"
    while time.monotonic() < deadline:
        inspect = _run_cmd(
            ["docker", "inspect", "--format", "{{.State.Running}} {{.State.Health.Status}}", container_id],
            check=False,
        )
        output = inspect.stdout.strip().split()
        if len(output) == 2:
            running, health_status = output
            last_status = health_status
            if running != "true":
                logs = _run_cmd(["docker", "logs", container_id], check=False)
                raise AssertionError(f"Container exited unexpectedly ({running}): {logs.stdout}\n{logs.stderr}")
            if health_status == "healthy":
                resp = httpx.get(f"http://127.0.0.1:{port}/ready", timeout=3.0)
                if resp.status_code == 200:
                    return
        time.sleep(0.5)

    logs = _run_cmd(["docker", "logs", container_id], check=False)
    raise TimeoutError(
        f"Container {container_id[:12]} did not become healthy in {timeout}s (last={last_status}):\n"
        f"{logs.stdout}\n{logs.stderr}"
    )


@contextmanager
def _running_container(
    models_dir: Path,
    *,
    env: dict[str, str] | None = None,
    memory: str | None = None,
    cpus: str | None = None,
) -> Iterator[tuple[str, str]]:
    """Start a temporary ``retail-ranker-api:latest`` container and guarantee cleanup."""
    port = _allocate_free_port()
    cmd = [
        "docker",
        "run",
        "-d",
        "-p",
        f"127.0.0.1:{port}:8000",
        "-v",
        f"{models_dir.resolve()}:/app/models:ro",
        "--health-interval=2s",
        "--health-start-period=2s",
    ]
    if memory is not None:
        cmd.extend(["--memory", memory])
    if cpus is not None:
        cmd.extend(["--cpus", cpus])
    for key, value in (env or {}).items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.append(IMAGE_NAME)

    started = _run_cmd(cmd)
    container_id = started.stdout.strip()
    try:
        _wait_for_healthy(container_id, port)
        yield container_id, f"http://127.0.0.1:{port}"
    finally:
        _run_cmd(["docker", "rm", "-f", container_id], check=False)


def test_container_compose_config_hygiene_non_root_and_fail_fast():
    compose_check = _run_cmd(["docker", "compose", "-f", str(COMPOSE_PATH), "config", "--quiet"])
    assert compose_check.returncode == 0

    id_check = _run_cmd(["docker", "run", "--rm", IMAGE_NAME, "id"])
    assert "uid=10001(appuser)" in id_check.stdout

    hygiene_script = (
        "import os, importlib.util; "
        "assert os.listdir('/app/models') == []; "
        "assert all(importlib.util.find_spec(p) is None for p in ('mlflow','pyspark','sklearn','dagster','flask')); "
        "import retail_ranker.api, configs.configs"
    )
    hygiene_check = _run_cmd(["docker", "run", "--rm", IMAGE_NAME, "python", "-c", hygiene_script])
    assert hygiene_check.returncode == 0

    fail_fast = _run_cmd(["docker", "run", "--rm", IMAGE_NAME], check=False, timeout=20.0)
    assert fail_fast.returncode != 0
    assert "Model artifact not found" in (fail_fast.stdout + fail_fast.stderr)


def test_container_env_overrides_read_only_mount_and_graceful_sigterm_shutdown(docker_bundle_dir: Path):
    bundle_dir = _write_readable_bundle(docker_bundle_dir / "models")
    with _running_container(
        bundle_dir,
        env={"MAX_CANDIDATES": "2", "TORCH_NUM_THREADS": "1"},
    ) as (container_id, base_url):
        env_check = _run_cmd(["docker", "exec", container_id, "printenv", "TORCH_NUM_THREADS"])
        assert env_check.stdout.strip() == "1"

        ro_check = _run_cmd(
            ["docker", "exec", container_id, "touch", "/app/models/should_fail"],
            check=False,
        )
        assert ro_check.returncode != 0
        assert "Read-only file system" in (ro_check.stdout + ro_check.stderr)

        ok_resp = httpx.post(
            f"{base_url}/v1/rank",
            json={"customer_id": 100, "candidate_stock_codes": ["SKU_A", "SKU_B"]},
            timeout=5.0,
        )
        assert ok_resp.status_code == 200

        over_cap_resp = httpx.post(
            f"{base_url}/v1/rank",
            json={"customer_id": 100, "candidate_stock_codes": ["SKU_A", "SKU_B", "SKU_C"]},
            timeout=5.0,
        )
        assert over_cap_resp.status_code == 422
        assert "max_candidates (2)" in over_cap_resp.text

        stop_start = time.monotonic()
        _run_cmd(["docker", "stop", "--time", "10", container_id], timeout=15.0)
        stop_elapsed = time.monotonic() - stop_start

        exit_code = _run_cmd(["docker", "inspect", "--format", "{{.State.ExitCode}}", container_id]).stdout.strip()
        logs = _run_cmd(["docker", "logs", container_id])
        combined_logs = logs.stdout + logs.stderr
        assert stop_elapsed < 5.0, f"Container took {stop_elapsed:.2f}s to stop (likely SIGKILL instead of SIGTERM)"
        assert exit_code == "0"
        assert "Shutting down" in combined_logs
        assert "Application shutdown complete" in combined_logs


def test_container_handles_concurrent_requests_within_resource_limits(docker_bundle_dir: Path):
    models_dir = generate_synthetic_serving_bundle(docker_bundle_dir / "models", seed=42)

    mappings = json.loads((models_dir / MAPPINGS_ARTIFACT_FILENAME).read_text(encoding="utf-8"))
    known_codes = list(mappings["item_to_idx"].keys())[:4]
    sample_country = next(iter(mappings["country_to_idx"].keys()))
    histories_df = pl.read_parquet(models_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
    returning_cid = int(
        histories_df.filter(pl.col("history_item_indices").list.eval(pl.element() > 0).list.any())
        .select("customer_id")
        .head(1)
        .item()
    )

    with _running_container(
        models_dir,
        env={"TORCH_NUM_THREADS": "2"},
        memory="1g",
        cpus="2.0",
    ) as (container_id, base_url):
        with httpx.Client(base_url=base_url, timeout=10.0) as client:

            def _send_dcn() -> dict:
                resp = client.post(
                    "/v1/rank",
                    json={
                        "customer_id": returning_cid,
                        "country": sample_country,
                        "month": 11,
                        "candidate_stock_codes": [*known_codes, "FAKE_SKU_999"],
                    },
                )
                assert resp.status_code == 200, resp.text
                return resp.json()

            def _send_pop() -> dict:
                resp = client.post(
                    "/v1/rank",
                    json={"country": sample_country, "candidate_stock_codes": known_codes},
                )
                assert resp.status_code == 200, resp.text
                return resp.json()

            def _send_health() -> float:
                t0 = time.perf_counter()
                resp = client.get("/health")
                elapsed = time.perf_counter() - t0
                assert resp.status_code == 200 and resp.json() == {"status": "ok"}
                return elapsed

            with ThreadPoolExecutor(max_workers=16) as pool:
                dcn_futures = [pool.submit(_send_dcn) for _ in range(12)]
                pop_futures = [pool.submit(_send_pop) for _ in range(12)]
                health_futures = [pool.submit(_send_health) for _ in range(8)]

                dcn_results = [f.result() for f in dcn_futures]
                pop_results = [f.result() for f in pop_futures]
                health_latencies = [f.result() for f in health_futures]

            expected_dcn_items = dcn_results[0]["items"]
            for body in dcn_results:
                assert body["model_used"] == "dcn"
                assert body["is_cold_start"] is False
                assert body["num_unknown_candidates"] == 1
                scores = [item["score"] for item in body["items"]]
                assert scores == sorted(scores, reverse=True)
                assert all(0.0 < score < 1.0 for score in scores[:-1])
                assert [item["rank"] for item in body["items"]] == list(range(1, len(known_codes) + 2))
                assert body["items"][-1] == {"stock_code": "FAKE_SKU_999", "score": 0.0, "rank": len(known_codes) + 1}
                assert body["items"] == expected_dcn_items

            for body in pop_results:
                assert body["model_used"] == "popularity"
                assert body["is_cold_start"] is True
                pop_scores = [item["score"] for item in body["items"]]
                assert pop_scores == sorted(pop_scores, reverse=True)
                assert [item["rank"] for item in body["items"]] == list(range(1, len(known_codes) + 1))

            assert max(health_latencies) < 1.0

            metrics_text = client.get("/metrics").text
            assert re.search(
                r'rank_requests_total\{[^}]*is_cold_start="false"[^}]*model_used="dcn"[^}]*\}\s+12\.0', metrics_text
            )
            assert re.search(
                r'rank_requests_total\{[^}]*is_cold_start="true"[^}]*model_used="popularity"[^}]*\}\s+12\.0',
                metrics_text,
            )
            assert "predicted_score_bucket" in metrics_text
            assert "http_request_duration_seconds" in metrics_text

        oom_killed = _run_cmd(["docker", "inspect", "--format", "{{.State.OOMKilled}}", container_id]).stdout.strip()
        assert oom_killed == "false"


def test_container_serves_updated_artifacts_after_restart(docker_bundle_dir: Path):
    bundle_dir = _write_readable_bundle(docker_bundle_dir / "models", popularity_scores={"SKU_A": 1.0, "SKU_B": 0.2})

    with _running_container(bundle_dir) as (container_id, base_url):
        first = httpx.post(
            f"{base_url}/v1/rank",
            json={"country": "United Kingdom", "candidate_stock_codes": ["SKU_A", "SKU_B"]},
            timeout=5.0,
        )
        assert first.status_code == 200
        assert first.json()["items"][0] == {"stock_code": "SKU_A", "score": 1.0, "rank": 1}

        # Swap persisted popularity artifact on host without rebuilding the image.
        _write_readable_bundle(bundle_dir, popularity_scores={"SKU_A": 0.2, "SKU_B": 1.0})
        _run_cmd(["docker", "restart", container_id], timeout=25.0)
        port = int(base_url.rsplit(":", maxsplit=1)[1])
        _wait_for_healthy(container_id, port)

        second = httpx.post(
            f"{base_url}/v1/rank",
            json={"country": "United Kingdom", "candidate_stock_codes": ["SKU_A", "SKU_B"]},
            timeout=5.0,
        )
        assert second.status_code == 200
        assert second.json()["items"][0] == {"stock_code": "SKU_B", "score": 1.0, "rank": 1}
