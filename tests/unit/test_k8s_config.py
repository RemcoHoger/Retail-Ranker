"""Unit tests validating Kubernetes (kind) manifests and Kustomize DTAP overlays.

Verifies static invariants across ``infra/k8s/kind-config.yaml``,
``infra/k8s/base/``, ``infra/k8s/overlays/{dev,test,acc,prod}/``, and
``Makefile`` targets without requiring a running Kubernetes cluster.
"""

from pathlib import Path

import yaml

from configs.configs import APIConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
K8S_DIR = REPO_ROOT / "infra" / "k8s"
KIND_CONFIG_PATH = K8S_DIR / "kind-config.yaml"
BASE_DIR = K8S_DIR / "base"
OVERLAYS_DIR = K8S_DIR / "overlays"
MAKEFILE_PATH = REPO_ROOT / "Makefile"

EXPECTED_NAMESPACE = "retail-ranker"
EXPECTED_APP_LABEL = "retail-ranker-api"
EXPECTED_CONFIGMAP_NAME = "retail-ranker-config"
EXPECTED_NODE_PORT = 30080
EXPECTED_HOST_PORT = 8001
EXPECTED_CONTAINER_PORT = 8000
EXPECTED_UID_GID = 10001
EXPECTED_BASE_CONFIG = {
    "APP_ENV": "base",
    "MODELS_DIR": "/app/models",
    "MAX_CANDIDATES": "500",
    "TORCH_NUM_THREADS": "2",
}
EXPECTED_DTAP_SETTINGS = {
    "dev": {"replicas": 1, "max_candidates": "500", "threads": "1", "cpu": "1", "memory": "512Mi"},
    "test": {"replicas": 1, "max_candidates": "200", "threads": "1", "cpu": "1", "memory": "512Mi"},
    "acc": {"replicas": 2, "max_candidates": "500", "threads": "2", "cpu": "2", "memory": "1Gi"},
    "prod": {"replicas": 2, "max_candidates": "500", "threads": "2", "cpu": "2", "memory": "1Gi"},
}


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


def test_kind_config_mounts_models_read_only_and_maps_node_port():
    config = _load_yaml(KIND_CONFIG_PATH)

    assert config["kind"] == "Cluster"
    assert config["name"] == EXPECTED_NAMESPACE
    nodes = config["nodes"]
    assert len(nodes) == 1
    assert nodes[0]["role"] == "control-plane"

    port_mappings = nodes[0]["extraPortMappings"]
    assert port_mappings == [
        {
            "containerPort": EXPECTED_NODE_PORT,
            "hostPort": EXPECTED_HOST_PORT,
            "protocol": "TCP",
        }
    ]

    mounts = nodes[0]["extraMounts"]
    assert mounts == [
        {
            "hostPath": "./models",
            "containerPath": "/var/models",
            "readOnly": True,
        }
    ]


def test_base_kustomization_uses_configmap_generator_and_lists_valid_resources():
    assert not (BASE_DIR / "configmap.yaml").exists()

    kustomization = _load_yaml(BASE_DIR / "kustomization.yaml")
    assert kustomization["kind"] == "Kustomization"
    assert kustomization["namespace"] == EXPECTED_NAMESPACE
    resources = kustomization["resources"]
    assert resources == ["namespace.yaml", "deployment.yaml", "service.yaml"]
    for resource_name in resources:
        resource_path = BASE_DIR / resource_name
        assert resource_path.is_file(), f"Missing base resource: {resource_path}"
        _load_yaml(resource_path)

    generators = kustomization["configMapGenerator"]
    assert len(generators) == 1
    assert generators[0]["name"] == EXPECTED_CONFIGMAP_NAME
    assert _parse_literals(generators[0]["literals"]) == EXPECTED_BASE_CONFIG


def test_base_namespace_matches_expected_name():
    namespace_manifest = _load_yaml(BASE_DIR / "namespace.yaml")
    assert namespace_manifest["kind"] == "Namespace"
    assert namespace_manifest["metadata"]["name"] == EXPECTED_NAMESPACE


def test_base_deployment_enforces_probes_non_root_security_and_limits():
    deployment = _load_yaml(BASE_DIR / "deployment.yaml")

    assert deployment["kind"] == "Deployment"
    assert deployment["metadata"]["name"] == EXPECTED_APP_LABEL
    assert deployment["metadata"]["namespace"] == EXPECTED_NAMESPACE

    spec = deployment["spec"]
    assert spec["strategy"] == {
        "type": "RollingUpdate",
        "rollingUpdate": {"maxUnavailable": 0, "maxSurge": 1},
    }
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
    assert api["image"] == "retail-ranker-api:latest"
    assert api["imagePullPolicy"] == "IfNotPresent"
    assert api["ports"] == [{"name": "http", "containerPort": EXPECTED_CONTAINER_PORT, "protocol": "TCP"}]
    assert api["envFrom"] == [{"configMapRef": {"name": EXPECTED_CONFIGMAP_NAME}}]
    assert api["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "capabilities": {"drop": ["ALL"]},
    }
    assert api["resources"] == {
        "requests": {"cpu": "250m", "memory": "256Mi"},
        "limits": {"cpu": "2", "memory": "1Gi"},
    }
    assert api["readinessProbe"]["httpGet"] == {"path": "/ready", "port": "http"}
    assert api["livenessProbe"]["httpGet"] == {"path": "/health", "port": "http"}
    assert api["volumeMounts"] == [{"name": "models", "mountPath": "/app/models", "readOnly": True}]
    assert pod_spec["volumes"] == [{"name": "models", "hostPath": {"path": "/var/models", "type": "Directory"}}]


def test_base_service_matches_deployment_selector_and_kind_node_port():
    service = _load_yaml(BASE_DIR / "service.yaml")

    assert service["kind"] == "Service"
    assert service["metadata"]["name"] == EXPECTED_APP_LABEL
    assert service["metadata"]["namespace"] == EXPECTED_NAMESPACE
    assert service["spec"]["type"] == "NodePort"
    assert service["spec"]["selector"] == {"app": EXPECTED_APP_LABEL}
    assert service["spec"]["ports"] == [
        {
            "name": "http",
            "port": EXPECTED_CONTAINER_PORT,
            "targetPort": "http",
            "nodePort": EXPECTED_NODE_PORT,
            "protocol": "TCP",
        }
    ]


def test_dtap_overlays_customize_replicas_configmap_and_limits(monkeypatch):
    base_kustomization = _load_yaml(BASE_DIR / "kustomization.yaml")
    base_literals = _parse_literals(base_kustomization["configMapGenerator"][0]["literals"])

    for env_name, expected in EXPECTED_DTAP_SETTINGS.items():
        overlay = _load_yaml(OVERLAYS_DIR / env_name / "kustomization.yaml")

        assert overlay["kind"] == "Kustomization"
        assert overlay["resources"] == ["../../base"]
        assert overlay["replicas"] == [{"name": EXPECTED_APP_LABEL, "count": expected["replicas"]}]

        generators = overlay["configMapGenerator"]
        assert len(generators) == 1
        assert generators[0]["name"] == EXPECTED_CONFIGMAP_NAME
        assert generators[0]["behavior"] == "merge"
        overlay_literals = _parse_literals(generators[0]["literals"])
        assert overlay_literals == {
            "APP_ENV": env_name,
            "MAX_CANDIDATES": expected["max_candidates"],
            "TORCH_NUM_THREADS": expected["threads"],
        }

        merged_env = {**base_literals, **overlay_literals}
        monkeypatch.setenv("MODELS_DIR", merged_env["MODELS_DIR"])
        monkeypatch.setenv("MAX_CANDIDATES", merged_env["MAX_CANDIDATES"])
        monkeypatch.setenv("TORCH_NUM_THREADS", merged_env["TORCH_NUM_THREADS"])
        parsed_api_config = APIConfig.from_env()
        assert parsed_api_config.artifacts_dir == "/app/models"
        assert parsed_api_config.max_candidates == int(expected["max_candidates"])
        assert parsed_api_config.torch_num_threads == int(expected["threads"])

        patches = overlay["patches"]
        assert len(patches) == 1
        assert patches[0]["target"] == {
            "kind": "Deployment",
            "name": EXPECTED_APP_LABEL,
            "namespace": EXPECTED_NAMESPACE,
        }
        dep_patch = yaml.safe_load(patches[0]["patch"])
        assert dep_patch["metadata"]["namespace"] == EXPECTED_NAMESPACE
        assert dep_patch["spec"]["template"]["spec"]["containers"] == [
            {
                "name": "api",
                "resources": {
                    "limits": {
                        "cpu": expected["cpu"],
                        "memory": expected["memory"],
                    }
                },
            }
        ]


def test_makefile_defines_kubernetes_targets():
    makefile_text = MAKEFILE_PATH.read_text(encoding="utf-8")

    for target in ("k8s-up:", "k8s-deploy:", "k8s-down:"):
        assert target in makefile_text
    assert "infra/k8s/kind-config.yaml" in makefile_text
    assert "kubectl apply -k infra/k8s/overlays/$(K8S_ENV)" in makefile_text
