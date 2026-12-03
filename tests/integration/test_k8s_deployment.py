"""Integration tests for Kubernetes Kustomize rendering and live ``kind`` deployments.

Verifies that Kustomize renders ``infra/k8s/base`` and DTAP overlays into valid
Kubernetes manifests with content-hashed ConfigMaps (triggering rollouts when
switching DTAP environments), and exercises live DTAP switching and pod
self-healing when a local ``kind`` cluster is running.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess

import httpx
import pytest
import yaml

from configs.configs import APIConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
K8S_DIR = REPO_ROOT / "infra" / "k8s"
BASE_DIR = K8S_DIR / "base"
OVERLAYS_DIR = K8S_DIR / "overlays"
EXPECTED_NAMESPACE = "retail-ranker"
EXPECTED_CLUSTER_NAME = "retail-ranker"
EXPECTED_DEPLOYMENT_NAME = "retail-ranker-api"
K8S_API_URL = os.environ.get("K8S_API_URL", "http://localhost:8001").rstrip("/")
ROLLOUT_TIMEOUT = "120s"

EXPECTED_RENDERED_OVERLAYS = {
    "dev": {"replicas": 1, "max_candidates": 500, "threads": 1, "cpu": "1", "memory": "512Mi"},
    "test": {"replicas": 1, "max_candidates": 200, "threads": 1, "cpu": "1", "memory": "512Mi"},
    "acc": {"replicas": 2, "max_candidates": 500, "threads": 2, "cpu": "2", "memory": "1Gi"},
    "prod": {"replicas": 2, "max_candidates": 500, "threads": 2, "cpu": "2", "memory": "1Gi"},
}


def _find_kustomize_command() -> list[str] | None:
    """Return the CLI prefix for rendering Kustomize overlays, or ``None`` if unavailable."""
    if shutil.which("kubectl"):
        return ["kubectl", "kustomize"]
    if shutil.which("kustomize"):
        return ["kustomize", "build"]
    return None


def _render_kustomize(cmd_prefix: list[str], target_dir: Path) -> dict[str, dict]:
    """Render a Kustomize directory and index resulting manifests by ``kind``."""
    proc = subprocess.run(
        [*cmd_prefix, str(target_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    docs = [doc for doc in yaml.safe_load_all(proc.stdout) if isinstance(doc, dict)]
    return {doc["kind"]: doc for doc in docs}


def _kubectl_apply_and_wait(overlay_name: str) -> None:
    """Apply a DTAP Kustomize overlay to the live ``kind`` cluster and wait for rollout."""
    subprocess.run(
        ["kubectl", "apply", "-k", str(OVERLAYS_DIR / overlay_name)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "kubectl",
            "-n",
            EXPECTED_NAMESPACE,
            "rollout",
            "status",
            f"deployment/{EXPECTED_DEPLOYMENT_NAME}",
            f"--timeout={ROLLOUT_TIMEOUT}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _get_ready_pod_names() -> list[str]:
    """Return names of Ready pods belonging to ``retail-ranker-api`` in the live cluster."""
    proc = subprocess.run(
        [
            "kubectl",
            "-n",
            EXPECTED_NAMESPACE,
            "get",
            "pods",
            "-l",
            f"app={EXPECTED_DEPLOYMENT_NAME}",
            "-o",
            "json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    pods = json.loads(proc.stdout).get("items", [])
    ready_pods: list[str] = []
    for pod in pods:
        conditions = pod.get("status", {}).get("conditions", [])
        if any(cond.get("type") == "Ready" and cond.get("status") == "True" for cond in conditions):
            ready_pods.append(pod["metadata"]["name"])
    return ready_pods


def test_kustomize_renders_base_and_dtap_overlays_with_unique_configmap_hashes(monkeypatch):
    cmd_prefix = _find_kustomize_command()
    if cmd_prefix is None:
        pytest.skip("Neither kubectl nor kustomize CLI is installed in this environment")

    base_docs = _render_kustomize(cmd_prefix, BASE_DIR)
    assert set(base_docs.keys()) == {"Namespace", "ConfigMap", "Deployment", "Service"}

    configmap_names: dict[str, str] = {}
    for env_name, expected in EXPECTED_RENDERED_OVERLAYS.items():
        docs = _render_kustomize(cmd_prefix, OVERLAYS_DIR / env_name)
        assert set(docs.keys()) == {"Namespace", "ConfigMap", "Deployment", "Service"}

        configmap = docs["ConfigMap"]
        deployment = docs["Deployment"]
        service = docs["Service"]

        assert configmap["metadata"]["namespace"] == EXPECTED_NAMESPACE
        assert deployment["metadata"]["namespace"] == EXPECTED_NAMESPACE
        assert service["metadata"]["namespace"] == EXPECTED_NAMESPACE

        cm_name = configmap["metadata"]["name"]
        assert cm_name.startswith("retail-ranker-config-")
        configmap_names[env_name] = cm_name

        cm_data = configmap["data"]
        assert cm_data["APP_ENV"] == env_name
        monkeypatch.setenv("MODELS_DIR", cm_data["MODELS_DIR"])
        monkeypatch.setenv("MAX_CANDIDATES", cm_data["MAX_CANDIDATES"])
        monkeypatch.setenv("TORCH_NUM_THREADS", cm_data["TORCH_NUM_THREADS"])
        parsed = APIConfig.from_env()
        assert parsed.max_candidates == expected["max_candidates"]
        assert parsed.torch_num_threads == expected["threads"]

        assert deployment["spec"]["replicas"] == expected["replicas"]
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        assert container["envFrom"] == [{"configMapRef": {"name": cm_name}}]
        assert container["resources"] == {
            "requests": {"cpu": "250m", "memory": "256Mi"},
            "limits": {"cpu": expected["cpu"], "memory": expected["memory"]},
        }
        assert container["readinessProbe"]["httpGet"]["path"] == "/ready"
        assert container["livenessProbe"]["httpGet"]["path"] == "/health"
        assert container["volumeMounts"] == [{"name": "models", "mountPath": "/app/models", "readOnly": True}]

    assert configmap_names["dev"] != configmap_names["test"]
    assert configmap_names["acc"] != configmap_names["prod"]


@pytest.mark.k8s
def test_live_kind_dtap_switching_and_pod_self_healing():
    if not shutil.which("kind") or not shutil.which("kubectl"):
        pytest.skip("kind and kubectl CLIs are required for live Kubernetes tests")

    clusters_proc = subprocess.run(["kind", "get", "clusters"], check=False, capture_output=True, text=True)
    if EXPECTED_CLUSTER_NAME not in clusters_proc.stdout.splitlines():
        pytest.skip(f"kind cluster {EXPECTED_CLUSTER_NAME!r} is not running")

    try:
        ready_resp = httpx.get(f"{K8S_API_URL}/ready", timeout=2.0)
        if ready_resp.status_code != 200:
            pytest.skip(f"Kubernetes API not ready at {K8S_API_URL}/ready (HTTP {ready_resp.status_code})")
    except httpx.HTTPError as exc:
        pytest.skip(f"Kubernetes API not reachable at {K8S_API_URL}: {exc}")

    candidates_201 = [f"SKU_{idx}" for idx in range(201)]
    payload = {"country": "United Kingdom", "month": 11, "candidate_stock_codes": candidates_201}

    try:
        _kubectl_apply_and_wait("dev")
        with httpx.Client(base_url=K8S_API_URL, timeout=5.0) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/ready").status_code == 200
            dev_resp = client.post("/v1/rank", json=payload)
            assert dev_resp.status_code == 200, dev_resp.text

        _kubectl_apply_and_wait("test")
        with httpx.Client(base_url=K8S_API_URL, timeout=5.0) as client:
            test_resp = client.post("/v1/rank", json=payload)
            assert test_resp.status_code == 422, test_resp.text

        _kubectl_apply_and_wait("acc")
        ready_before = _get_ready_pod_names()
        assert len(ready_before) == 2

        subprocess.run(
            ["kubectl", "-n", EXPECTED_NAMESPACE, "delete", "pod", ready_before[0], "--wait=false"],
            check=True,
            capture_output=True,
            text=True,
        )
        _kubectl_apply_and_wait("acc")
        ready_after = _get_ready_pod_names()
        assert len(ready_after) == 2
        assert httpx.get(f"{K8S_API_URL}/ready", timeout=5.0).status_code == 200
    finally:
        _kubectl_apply_and_wait("dev")
