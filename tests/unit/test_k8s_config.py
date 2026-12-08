"""Unit tests validating Kubernetes deployment security/probe invariants and DTAP overlays.

Verifies static security, probe, and ``APIConfig.from_env()`` compatibility
invariants across ``infra/k8s/base/`` and ``infra/k8s/overlays/{dev,test,acc,prod}/``
without requiring a running Kubernetes cluster.
"""

from pathlib import Path

import yaml

from configs.configs import APIConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
K8S_DIR = REPO_ROOT / "infra" / "k8s"
BASE_DIR = K8S_DIR / "base"
OVERLAYS_DIR = K8S_DIR / "overlays"

EXPECTED_NAMESPACE = "retail-ranker"
EXPECTED_APP_LABEL = "retail-ranker-api"
EXPECTED_CONFIGMAP_NAME = "retail-ranker-config"
EXPECTED_UID_GID = 10001
DTAP_OVERLAYS = ("dev", "test", "acc", "prod")


def _load_yaml(path: Path) -> dict:
    """Load a YAML file and assert it deserializes to a dictionary."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Expected YAML mapping in {path}"
    return data


def _parse_literals(literals: list[str]) -> dict[str, str]:
    """Parse Kustomize ``KEY=VALUE`` configMapGenerator literals into a dictionary."""
    parsed: dict[str, str] = {}
    for entry in literals:
        key, value = entry.split("=", maxsplit=1)
        parsed[key] = value
    return parsed


def test_base_deployment_enforces_probes_non_root_security_and_limits():
    deployment = _load_yaml(BASE_DIR / "deployment.yaml")

    assert deployment["kind"] == "Deployment"
    assert deployment["metadata"]["name"] == EXPECTED_APP_LABEL
    assert deployment["metadata"]["namespace"] == EXPECTED_NAMESPACE

    spec = deployment["spec"]
    assert spec["strategy"]["type"] == "RollingUpdate"
    assert spec["strategy"]["rollingUpdate"]["maxUnavailable"] == 0
    assert spec["selector"]["matchLabels"] == {"app": EXPECTED_APP_LABEL}

    pod_spec = spec["template"]["spec"]
    assert pod_spec["securityContext"] == {
        "runAsNonRoot": True,
        "runAsUser": EXPECTED_UID_GID,
        "runAsGroup": EXPECTED_UID_GID,
    }

    containers = pod_spec["containers"]
    assert len(containers) == 1
    api = containers[0]
    assert api["name"] == "api"
    assert isinstance(api["image"], str) and api["image"].strip()
    assert api["envFrom"] == [{"configMapRef": {"name": EXPECTED_CONFIGMAP_NAME}}]
    assert api["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "capabilities": {"drop": ["ALL"]},
    }
    resources = api["resources"]
    assert resources["requests"]["cpu"] and resources["requests"]["memory"]
    assert resources["limits"]["cpu"] and resources["limits"]["memory"]
    assert api["readinessProbe"]["httpGet"]["path"] == "/ready"
    assert api["livenessProbe"]["httpGet"]["path"] == "/health"
    assert api["volumeMounts"] == [{"name": "models", "mountPath": "/app/models", "readOnly": True}]


def test_dtap_overlays_customize_replicas_configmap_and_limits(monkeypatch):
    base_kustomization = _load_yaml(BASE_DIR / "kustomization.yaml")
    base_literals = _parse_literals(base_kustomization["configMapGenerator"][0]["literals"])

    for env_name in DTAP_OVERLAYS:
        overlay = _load_yaml(OVERLAYS_DIR / env_name / "kustomization.yaml")

        assert overlay["kind"] == "Kustomization"
        assert overlay["resources"] == ["../../base"]
        replicas = overlay["replicas"]
        assert len(replicas) == 1
        assert replicas[0]["name"] == EXPECTED_APP_LABEL
        replica_count = replicas[0]["count"]
        assert isinstance(replica_count, int) and not isinstance(replica_count, bool) and replica_count >= 1

        generators = overlay["configMapGenerator"]
        assert len(generators) == 1
        assert generators[0]["name"] == EXPECTED_CONFIGMAP_NAME
        assert generators[0]["behavior"] == "merge"
        overlay_literals = _parse_literals(generators[0]["literals"])
        assert overlay_literals["APP_ENV"] == env_name

        merged_env = {**base_literals, **overlay_literals}
        monkeypatch.setenv("MODELS_DIR", merged_env["MODELS_DIR"])
        monkeypatch.setenv("MAX_CANDIDATES", merged_env["MAX_CANDIDATES"])
        monkeypatch.setenv("TORCH_NUM_THREADS", merged_env["TORCH_NUM_THREADS"])
        parsed_api_config = APIConfig.from_env()
        assert parsed_api_config.artifacts_dir == "/app/models"
        assert parsed_api_config.max_candidates >= 1
        assert parsed_api_config.torch_num_threads is not None and parsed_api_config.torch_num_threads >= 1

        patches = overlay["patches"]
        assert len(patches) == 1
        assert patches[0]["target"] == {
            "kind": "Deployment",
            "name": EXPECTED_APP_LABEL,
            "namespace": EXPECTED_NAMESPACE,
        }
        dep_patch = yaml.safe_load(patches[0]["patch"])
        assert dep_patch["metadata"]["namespace"] == EXPECTED_NAMESPACE
        patch_containers = dep_patch["spec"]["template"]["spec"]["containers"]
        assert len(patch_containers) == 1
        assert patch_containers[0]["name"] == "api"
        limits = patch_containers[0]["resources"]["limits"]
        assert limits["cpu"] and limits["memory"]
