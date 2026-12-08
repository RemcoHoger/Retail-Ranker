"""Unit tests for ``scripts/profile_resources.py``.

Covers offline target resolution, process-tree RSS/CPU sampling, real subprocess
``psutil`` + ``getrusage`` profiling, ``docker stats`` JSON parsing, and
Prometheus querying without requiring a running Docker/Prometheus stack.
"""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import httpx
import psutil
import pytest

from scripts.profile_resources import (
    BYTES_PER_MIB,
    ContainerStats,
    PrometheusStats,
    collect_docker_stats,
    collect_prometheus_stats,
    profile_offline_command,
    profile_serving_stack,
    query_prometheus_scalar,
    resolve_offline_command,
    sample_process_tree,
)


def test_resolve_offline_command_handles_presets_custom_commands_and_errors(tmp_path: Path):
    fake_python = tmp_path / "python"
    fake_python.write_text("", encoding="utf-8")

    assert resolve_offline_command(None, None, python_executable=str(fake_python)) == [
        str(fake_python),
        "-m",
        "retail_ranker.training",
    ]
    assert resolve_offline_command("training", [], python_executable=str(fake_python)) == [
        str(fake_python),
        "-m",
        "retail_ranker.training",
    ]
    assert resolve_offline_command("dagster", None, python_executable=str(fake_python)) == [
        "dagster",
        "asset",
        "materialize",
        "--select",
        "*",
        "-m",
        "infra.dagster",
    ]

    dagster_bin = tmp_path / "dagster"
    dagster_bin.write_text("", encoding="utf-8")
    assert resolve_offline_command("dagster", None, python_executable=str(fake_python)) == [
        str(dagster_bin),
        "asset",
        "materialize",
        "--select",
        "*",
        "-m",
        "infra.dagster",
    ]

    assert resolve_offline_command(None, ["--", "echo", "ok"]) == ["echo", "ok"]
    assert resolve_offline_command(None, ["echo", "ok"]) == ["echo", "ok"]

    with pytest.raises(ValueError, match="cannot be empty"):
        resolve_offline_command(None, ["--"])

    with pytest.raises(ValueError, match="not both"):
        resolve_offline_command("training", ["--", "echo", "ok"])

    with pytest.raises(ValueError, match="Unsupported offline target"):
        resolve_offline_command("bogus", None)


def test_sample_process_tree_aggregates_caches_and_prunes_exited_children():
    class FakeProc:
        def __init__(self, pid: int, rss_bytes: int, cpu_pct: float, children: list["FakeProc"] | None = None):
            self.pid = pid
            self._rss_bytes = rss_bytes
            self._cpu_pct = cpu_pct
            self._children = children or []
            self.cpu_calls = 0

        def children(self, recursive: bool = False) -> list["FakeProc"]:
            assert recursive is True
            return list(self._children)

        def memory_info(self) -> SimpleNamespace:
            return SimpleNamespace(rss=self._rss_bytes)

        def cpu_percent(self, interval: float | None = None) -> float:
            assert interval is None
            self.cpu_calls += 1
            return self._cpu_pct

    child_ok = FakeProc(pid=20, rss_bytes=20 * BYTES_PER_MIB, cpu_pct=12.5)
    child_denied = FakeProc(pid=30, rss_bytes=10 * BYTES_PER_MIB, cpu_pct=5.0)

    def _raise_denied() -> SimpleNamespace:
        raise psutil.AccessDenied(pid=30)

    child_denied.memory_info = _raise_denied  # type: ignore[method-assign]
    root = FakeProc(pid=10, rss_bytes=30 * BYTES_PER_MIB, cpu_pct=25.0, children=[child_ok, child_denied])
    tracked: dict[int, psutil.Process] = {}

    rss_mib, cpu_pct, count = sample_process_tree(root, tracked)  # type: ignore[arg-type]

    assert rss_mib == pytest.approx(50.0)
    assert cpu_pct == pytest.approx(37.5)
    assert count == 2
    assert set(tracked.keys()) == {10, 20}

    # On a follow-up tick with child_ok gone, tracked reuses root and prunes pid 20.
    root._children = []
    rss_mib_2, cpu_pct_2, count_2 = sample_process_tree(root, tracked)  # type: ignore[arg-type]

    assert rss_mib_2 == pytest.approx(30.0)
    assert cpu_pct_2 == pytest.approx(25.0)
    assert count_2 == 1
    assert set(tracked.keys()) == {10}
    assert root.cpu_calls == 2

    def _raise_no_such_process(recursive: bool = False) -> list[FakeProc]:
        raise psutil.NoSuchProcess(pid=10)

    root.children = _raise_no_such_process  # type: ignore[method-assign]
    assert sample_process_tree(root, tracked) == (0.0, 0.0, 0)
    assert tracked == {}


def test_profile_offline_command_collects_samples_and_kernel_rusage(capsys):
    with pytest.raises(ValueError, match="must not be empty"):
        profile_offline_command([])

    for bad_interval in (0.0, -1.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="must be positive"):
            profile_offline_command(["echo", "hi"], interval_seconds=bad_interval)  # type: ignore[arg-type]

    # Exercise real psutil.Popen, process-tree sampling, and kernel getrusage on a fast subprocess.
    cmd = [sys.executable, "-c", "import time; buf = bytearray(1024 * 1024); time.sleep(0.08)"]
    result = profile_offline_command(cmd, interval_seconds=0.02)

    captured = capsys.readouterr().out
    assert "Peak:" in captured
    assert result.command == tuple(cmd)
    assert result.exit_code == 0
    assert result.elapsed_seconds > 0.0
    assert len(result.samples) >= 1
    assert result.peak_rss_mib > 0.0
    assert result.avg_rss_mib > 0.0
    assert result.peak_rss_mib >= result.avg_rss_mib
    assert result.kernel_max_rss_mib > 0.0
    assert result.peak_cpu_percent >= 0.0
    assert result.user_cpu_seconds >= 0.0
    assert result.system_cpu_seconds >= 0.0
    assert result.avg_cpu_percent >= 0.0


def test_collect_docker_stats_parses_rows_and_handles_failures(monkeypatch: pytest.MonkeyPatch):
    stdout = (
        '{"Name":"infra-api-1","CPUPerc":"12.34%","MemUsage":"210MiB / 1GiB",'
        '"MemPerc":"20.50%","NetIO":"1kB / 2kB","BlockIO":"0B / 0B"}\n'
        "\n"
        '{"Name":"infra-prometheus-1","CPUPerc":"1.00%","MemUsage":"50MiB / 8GiB",'
        '"MemPerc":"0.60%","NetIO":"3kB / 4kB","BlockIO":"0B / 0B"}\n'
    )
    monkeypatch.setattr(
        "scripts.profile_resources.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=""),
    )
    containers, err = collect_docker_stats()
    assert err is None
    assert len(containers) == 2
    assert containers[0] == ContainerStats(
        name="infra-api-1",
        cpu_percent="12.34%",
        mem_usage="210MiB / 1GiB",
        mem_percent="20.50%",
        net_io="1kB / 2kB",
        block_io="0B / 0B",
    )

    def _raise_missing(*_a, **_kw):
        raise FileNotFoundError("docker")

    monkeypatch.setattr("scripts.profile_resources.subprocess.run", _raise_missing)
    assert collect_docker_stats() == ((), "docker CLI not found in PATH")

    def _raise_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="docker", timeout=10)

    monkeypatch.setattr("scripts.profile_resources.subprocess.run", _raise_timeout)
    assert collect_docker_stats() == ((), "docker stats timed out after 10s")

    monkeypatch.setattr(
        "scripts.profile_resources.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="daemon stopped\n"),
    )
    assert collect_docker_stats() == ((), "daemon stopped")

    monkeypatch.setattr(
        "scripts.profile_resources.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=[], returncode=0, stdout="{not-json\n", stderr=""),
    )
    containers, err = collect_docker_stats()
    assert containers == ()
    assert err is not None and err.startswith("invalid docker stats JSON:")


def test_prometheus_queries_and_serving_stack_snapshots(monkeypatch: pytest.MonkeyPatch):
    class FakeResponse:
        def __init__(self, payload: dict):
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def _fake_get(_url: str, params: dict, timeout: float):
        assert timeout > 0
        if "resident_memory" in params["query"]:
            return FakeResponse({"data": {"result": [{"value": [1, str(128 * BYTES_PER_MIB)]}]}})
        return FakeResponse({"data": {"result": [{"value": [1, "0.25"]}]}})

    monkeypatch.setattr("scripts.profile_resources.httpx.get", _fake_get)
    prom = collect_prometheus_stats("http://localhost:9090/")
    assert prom == PrometheusStats(available=True, rss_mib=128.0, cpu_cores_1m=0.25)

    monkeypatch.setattr(
        "scripts.profile_resources.httpx.get",
        lambda *_a, **_kw: FakeResponse({"data": {"result": []}}),
    )
    assert query_prometheus_scalar("http://localhost:9090", "up") is None
    assert collect_prometheus_stats("http://localhost:9090") == PrometheusStats(
        available=True,
        rss_mib=None,
        cpu_cores_1m=None,
    )

    for non_finite_str in ("NaN", "+Inf", "-Inf"):
        monkeypatch.setattr(
            "scripts.profile_resources.httpx.get",
            lambda *_a, val=non_finite_str, **_kw: FakeResponse({"data": {"result": [{"value": [1, val]}]}}),
        )
        with pytest.raises(ValueError, match="non-finite scalar value"):
            query_prometheus_scalar("http://localhost:9090", "up")
        non_finite_stats = collect_prometheus_stats("http://localhost:9090")
        assert non_finite_stats.available is False
        assert non_finite_stats.error is not None and "non-finite" in non_finite_stats.error

    def _raise_http(*_a, **_kw):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("scripts.profile_resources.httpx.get", _raise_http)
    failed = collect_prometheus_stats("http://localhost:9090")
    assert failed.available is False
    assert failed.error == "connection refused"

    for bad_samples in (0, -2, True, False, 1.5):
        with pytest.raises(ValueError, match="at least 1"):
            profile_serving_stack(samples=bad_samples)  # type: ignore[arg-type]
    for bad_interval in (0.0, -0.5, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="must be positive"):
            profile_serving_stack(samples=1, interval_seconds=bad_interval)  # type: ignore[arg-type]

    sleep_calls: list[float] = []
    monkeypatch.setattr("scripts.profile_resources.collect_docker_stats", lambda: ((), None))
    monkeypatch.setattr(
        "scripts.profile_resources.collect_prometheus_stats",
        lambda _url: PrometheusStats(available=True, rss_mib=64.0, cpu_cores_1m=0.1),
    )
    monkeypatch.setattr("scripts.profile_resources.time.sleep", sleep_calls.append)

    snapshots = profile_serving_stack(samples=2, interval_seconds=1.5)
    assert len(snapshots) == 2
    assert sleep_calls == [1.5]
