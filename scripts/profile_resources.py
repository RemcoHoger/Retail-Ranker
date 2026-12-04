"""Profile CPU and memory usage for offline pipelines and online serving containers.

Supports two subcommands:
  - ``offline``: Runs an offline command (default ``retail_ranker.training`` or
    ``dagster`` asset materialization), samples per-interval process-tree RAM/CPU
    via ``psutil``, and prints an OS-level peak resource summary via
    ``resource.getrusage`` (kernel ``ru_maxrss``, user/system CPU time, and
    multi-core CPU percentage).
  - ``serving``: Inspects running Docker containers via ``docker stats --no-stream``
    and queries Prometheus for ``retail-ranker-api`` resident memory and CPU rate.

Examples:
    ./venv/bin/python scripts/profile_resources.py offline --target training
    ./venv/bin/python scripts/profile_resources.py offline --target dagster
    ./venv/bin/python scripts/profile_resources.py offline -- ./venv/bin/python scripts/xlsx_to_parquet.py
    ./venv/bin/python scripts/profile_resources.py serving --samples 5 --interval 2

Dependencies:
    - ``psutil`` for cross-platform process tree RSS/CPU sampling.
    - ``httpx`` for Prometheus HTTP API queries.
    - Python stdlib ``resource`` (Linux reports ``ru_maxrss`` in KiB).
"""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import httpx
import psutil

BYTES_PER_MIB = 1024 * 1024
KIB_PER_MIB = 1024.0
MIB_PER_GIB = 1024.0
DEFAULT_OFFLINE_INTERVAL_SECONDS = 0.5
DEFAULT_SERVING_INTERVAL_SECONDS = 2.0
DEFAULT_SERVING_SAMPLES = 1
DEFAULT_PROMETHEUS_URL = "http://localhost:9090"
PROMETHEUS_TIMEOUT_SECONDS = 3.0
DOCKER_STATS_TIMEOUT_SECONDS = 10.0
PROMETHEUS_RSS_QUERY = 'process_resident_memory_bytes{job="retail-ranker-api"}'
PROMETHEUS_CPU_QUERY = 'rate(process_cpu_seconds_total{job="retail-ranker-api"}[1m])'
OFFLINE_TARGET_TRAINING = "training"
OFFLINE_TARGET_DAGSTER = "dagster"
SUPPORTED_OFFLINE_TARGETS = (OFFLINE_TARGET_TRAINING, OFFLINE_TARGET_DAGSTER)


@dataclass(frozen=True)
class ResourceSample:
    """Point-in-time process-tree CPU and memory sample."""

    elapsed_seconds: float
    rss_mib: float
    cpu_percent: float
    process_count: int


@dataclass(frozen=True)
class OfflineProfileResult:
    """Aggregated resource measurements for a completed offline command."""

    command: tuple[str, ...]
    exit_code: int
    elapsed_seconds: float
    peak_rss_mib: float
    kernel_max_rss_mib: float
    avg_rss_mib: float
    peak_cpu_percent: float
    avg_cpu_percent: float
    user_cpu_seconds: float
    system_cpu_seconds: float
    samples: tuple[ResourceSample, ...]


@dataclass(frozen=True)
class ContainerStats:
    """Resource metrics parsed from a single ``docker stats --no-stream`` row."""

    name: str
    cpu_percent: str
    mem_usage: str
    mem_percent: str
    net_io: str
    block_io: str


@dataclass(frozen=True)
class PrometheusStats:
    """Prometheus query snapshot for the ``retail-ranker-api`` scrape target."""

    available: bool
    rss_mib: float | None
    cpu_cores_1m: float | None
    error: str | None = None


@dataclass(frozen=True)
class ServingSnapshot:
    """Combined Docker and Prometheus resource snapshot for the serving stack."""

    elapsed_seconds: float
    containers: tuple[ContainerStats, ...]
    docker_error: str | None
    prometheus: PrometheusStats


def resolve_offline_command(
    target: str | None,
    custom_command: list[str] | None,
    python_executable: str = sys.executable,
) -> list[str]:
    """Resolve the CLI command to execute for an offline profiling run.

    Args:
        target: Named pipeline preset (``"training"`` or ``"dagster"``), or ``None``.
        custom_command: Explicit command tokens passed after optional ``"--"``.
        python_executable: Python interpreter path used to build preset commands.

    Returns:
        Argument list suitable for ``psutil.Popen``.

    Raises:
        ValueError: If both ``target`` and a custom command are provided, if ``"--"``
            is passed with no command, or if ``target`` is unrecognized.
    """
    raw_custom = list(custom_command or [])
    has_separator = bool(raw_custom and raw_custom[0] == "--")
    cleaned_custom = raw_custom[1:] if has_separator else raw_custom

    if has_separator and not cleaned_custom:
        raise ValueError("Custom command after '--' cannot be empty.")
    if target is not None and cleaned_custom:
        raise ValueError("Specify either --target or a custom command, not both.")
    if cleaned_custom:
        return cleaned_custom

    resolved_target = OFFLINE_TARGET_TRAINING if target is None else target
    if resolved_target == OFFLINE_TARGET_TRAINING:
        return [python_executable, "-m", "retail_ranker.training"]
    if resolved_target == OFFLINE_TARGET_DAGSTER:
        dagster_candidate = Path(python_executable).parent / OFFLINE_TARGET_DAGSTER
        dagster_bin = str(dagster_candidate) if dagster_candidate.is_file() else OFFLINE_TARGET_DAGSTER
        return [dagster_bin, "asset", "materialize", "--select", "*", "-m", "infra.dagster"]

    raise ValueError(f"Unsupported offline target: {resolved_target!r}")


def sample_process_tree(
    root_proc: psutil.Process,
    tracked: dict[int, psutil.Process],
) -> tuple[float, float, int]:
    """Sample total RSS MiB, CPU percent, and live process count for a process tree.

    Maintains cached ``psutil.Process`` handles in ``tracked`` keyed by PID so
    successive ``cpu_percent(interval=None)`` calls return accurate interval CPU usage.

    Args:
        root_proc: Root process launched for the offline workload.
        tracked: Mutable PID-to-Process cache updated in place across polling ticks.

    Returns:
        Tuple of ``(total_rss_mib, total_cpu_percent, active_process_count)``.
    """
    try:
        candidates = [root_proc, *root_proc.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        tracked.clear()
        return 0.0, 0.0, 0

    total_rss_bytes = 0
    total_cpu_percent = 0.0
    active_pids: set[int] = set()

    for proc in candidates:
        cached = tracked.get(proc.pid, proc)
        try:
            rss_bytes = cached.memory_info().rss
            cpu_pct = cached.cpu_percent(interval=None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            tracked.pop(proc.pid, None)
            continue
        tracked[proc.pid] = cached
        active_pids.add(proc.pid)
        total_rss_bytes += rss_bytes
        total_cpu_percent += cpu_pct

    for stale_pid in [pid for pid in tracked if pid not in active_pids]:
        del tracked[stale_pid]

    return total_rss_bytes / BYTES_PER_MIB, total_cpu_percent, len(active_pids)


def _validate_positive_interval(interval_seconds: float) -> None:
    """Ensure a polling interval is a finite real number strictly greater than zero."""
    if (
        isinstance(interval_seconds, bool)
        or not isinstance(interval_seconds, (int, float))
        or not math.isfinite(interval_seconds)
        or interval_seconds <= 0
    ):
        raise ValueError("interval_seconds must be positive and finite.")


def profile_offline_command(
    command: list[str],
    interval_seconds: float = DEFAULT_OFFLINE_INTERVAL_SECONDS,
) -> OfflineProfileResult:
    """Execute ``command`` while streaming periodic RAM/CPU telemetry to stdout.

    Args:
        command: Non-empty command argument vector to execute.
        interval_seconds: Polling interval in seconds between samples.

    Returns:
        Aggregated peak, average, and kernel ``getrusage`` metrics for the run.

    Raises:
        ValueError: If ``command`` is empty or ``interval_seconds`` is not
            a positive finite number.
    """
    if not command:
        raise ValueError("command must not be empty.")
    _validate_positive_interval(interval_seconds)

    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic()
    proc = psutil.Popen(command)
    tracked: dict[int, psutil.Process] = {}
    samples: list[ResourceSample] = []

    while proc.poll() is None:
        rss_mib, cpu_pct, proc_count = sample_process_tree(proc, tracked)
        elapsed = time.monotonic() - start
        samples.append(
            ResourceSample(
                elapsed_seconds=elapsed,
                rss_mib=rss_mib,
                cpu_percent=cpu_pct,
                process_count=proc_count,
            )
        )
        running_peak = max(sample.rss_mib for sample in samples)
        print(
            f"[{elapsed:6.1f}s] RAM: {rss_mib:7.1f} MiB | Peak: {running_peak:7.1f} MiB"
            f" | CPU: {cpu_pct:5.1f}% | Procs: {proc_count}"
        )
        time.sleep(interval_seconds)

    exit_code = proc.wait()
    elapsed_seconds = time.monotonic() - start
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)

    user_cpu_seconds = max(0.0, usage_after.ru_utime - usage_before.ru_utime)
    system_cpu_seconds = max(0.0, usage_after.ru_stime - usage_before.ru_stime)
    kernel_max_rss_mib = usage_after.ru_maxrss / KIB_PER_MIB
    avg_cpu_percent = (
        ((user_cpu_seconds + system_cpu_seconds) / elapsed_seconds * 100.0) if elapsed_seconds > 0 else 0.0
    )
    peak_rss_mib = max((sample.rss_mib for sample in samples), default=0.0)
    avg_rss_mib = (sum(sample.rss_mib for sample in samples) / len(samples)) if samples else 0.0
    peak_cpu_percent = max((sample.cpu_percent for sample in samples), default=0.0)

    return OfflineProfileResult(
        command=tuple(command),
        exit_code=exit_code,
        elapsed_seconds=elapsed_seconds,
        peak_rss_mib=peak_rss_mib,
        kernel_max_rss_mib=kernel_max_rss_mib,
        avg_rss_mib=avg_rss_mib,
        peak_cpu_percent=peak_cpu_percent,
        avg_cpu_percent=avg_cpu_percent,
        user_cpu_seconds=user_cpu_seconds,
        system_cpu_seconds=system_cpu_seconds,
        samples=tuple(samples),
    )


def collect_docker_stats() -> tuple[tuple[ContainerStats, ...], str | None]:
    """Capture a single JSON snapshot from ``docker stats --no-stream``.

    Returns:
        Pair ``(containers, error_message)`` where ``error_message`` is ``None`` on success.
    """
    try:
        completed = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{json .}}"],
            capture_output=True,
            text=True,
            timeout=DOCKER_STATS_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError:
        return (), "docker CLI not found in PATH"
    except subprocess.TimeoutExpired:
        return (), f"docker stats timed out after {DOCKER_STATS_TIMEOUT_SECONDS:.0f}s"

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        return (), detail

    containers: list[ContainerStats] = []
    for raw_line in completed.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            return (), f"invalid docker stats JSON: {exc}"
        containers.append(
            ContainerStats(
                name=str(payload.get("Name", "")),
                cpu_percent=str(payload.get("CPUPerc", "")),
                mem_usage=str(payload.get("MemUsage", "")),
                mem_percent=str(payload.get("MemPerc", "")),
                net_io=str(payload.get("NetIO", "")),
                block_io=str(payload.get("BlockIO", "")),
            )
        )
    return tuple(containers), None


def query_prometheus_scalar(prometheus_url: str, promql: str) -> float | None:
    """Evaluate an instant PromQL query and return the first scalar metric value.

    Args:
        prometheus_url: Base URL of the Prometheus server.
        promql: PromQL query string.

    Returns:
        Parsed finite float value, or ``None`` if the instant vector result is empty.

    Raises:
        ValueError: If Prometheus returns a non-numeric or non-finite scalar string.
    """
    response = httpx.get(
        f"{prometheus_url.rstrip('/')}/api/v1/query",
        params={"query": promql},
        timeout=PROMETHEUS_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    results = response.json()["data"]["result"]
    if not results:
        return None
    raw_value = results[0]["value"][1]
    parsed_value = float(raw_value)
    if not math.isfinite(parsed_value):
        raise ValueError(f"Prometheus returned non-finite scalar value: {raw_value!r}")
    return parsed_value


def collect_prometheus_stats(prometheus_url: str = DEFAULT_PROMETHEUS_URL) -> PrometheusStats:
    """Query Prometheus for live ``retail-ranker-api`` RSS memory and CPU core usage.

    Args:
        prometheus_url: Base URL of the Prometheus HTTP API.

    Returns:
        ``PrometheusStats`` describing availability, resident memory in MiB, and CPU rate.
    """
    try:
        rss_bytes = query_prometheus_scalar(prometheus_url, PROMETHEUS_RSS_QUERY)
        cpu_cores = query_prometheus_scalar(prometheus_url, PROMETHEUS_CPU_QUERY)
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        return PrometheusStats(available=False, rss_mib=None, cpu_cores_1m=None, error=str(exc))

    rss_mib = (rss_bytes / BYTES_PER_MIB) if rss_bytes is not None else None
    return PrometheusStats(available=True, rss_mib=rss_mib, cpu_cores_1m=cpu_cores)


def profile_serving_stack(
    prometheus_url: str = DEFAULT_PROMETHEUS_URL,
    samples: int = DEFAULT_SERVING_SAMPLES,
    interval_seconds: float = DEFAULT_SERVING_INTERVAL_SECONDS,
) -> list[ServingSnapshot]:
    """Collect one or more Docker and Prometheus snapshots for the serving stack.

    Args:
        prometheus_url: Base URL of the Prometheus HTTP API.
        samples: Number of snapshots to record (must be at least 1).
        interval_seconds: Delay in seconds between consecutive snapshots.

    Returns:
        List of captured ``ServingSnapshot`` objects.

    Raises:
        ValueError: If ``samples`` is not an integer >= 1 or
            ``interval_seconds`` is not a positive finite number.
    """
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be an integer at least 1.")
    _validate_positive_interval(interval_seconds)

    start = time.monotonic()
    snapshots: list[ServingSnapshot] = []
    for index in range(samples):
        containers, docker_error = collect_docker_stats()
        prometheus = collect_prometheus_stats(prometheus_url)
        snapshots.append(
            ServingSnapshot(
                elapsed_seconds=time.monotonic() - start,
                containers=containers,
                docker_error=docker_error,
                prometheus=prometheus,
            )
        )
        if index < samples - 1:
            time.sleep(interval_seconds)
    return snapshots


def format_offline_summary(result: OfflineProfileResult) -> str:
    """Format an ``OfflineProfileResult`` into a human-readable multi-line report."""
    lines = [
        "\n--- Offline Resource Summary ---",
        f"Command:              {' '.join(result.command)}",
        f"Exit code:            {result.exit_code}",
        f"Elapsed wall time:    {result.elapsed_seconds:.2f} s ({len(result.samples)} samples)",
        (f"Sampled Peak RAM:     {result.peak_rss_mib:.1f} MiB ({result.peak_rss_mib / MIB_PER_GIB:.3f} GiB)"),
        (
            f"Kernel Max RSS:       {result.kernel_max_rss_mib:.1f} MiB "
            f"({result.kernel_max_rss_mib / MIB_PER_GIB:.3f} GiB)"
        ),
        f"Sampled Avg RAM:      {result.avg_rss_mib:.1f} MiB",
        f"Sampled Peak CPU:     {result.peak_cpu_percent:.1f}%",
        f"Avg Multi-Core CPU:   {result.avg_cpu_percent:.1f}%",
        f"CPU Time (user/sys):  {result.user_cpu_seconds:.2f}s / {result.system_cpu_seconds:.2f}s",
    ]
    return "\n".join(lines)


def format_serving_snapshot(snapshot: ServingSnapshot) -> str:
    """Format a ``ServingSnapshot`` for terminal display."""
    lines = [f"\n--- Serving Snapshot ({snapshot.elapsed_seconds:.1f}s) ---"]
    if snapshot.docker_error is not None:
        lines.append(f"Docker stats: unavailable ({snapshot.docker_error})")
    elif not snapshot.containers:
        lines.append("Docker stats: no running containers")
    else:
        lines.append("Docker containers:")
        for container in snapshot.containers:
            lines.append(
                f"  {container.name}: CPU {container.cpu_percent} | "
                f"MEM {container.mem_usage} ({container.mem_percent}) | "
                f"NET {container.net_io} | BLOCK {container.block_io}"
            )

    prom = snapshot.prometheus
    if not prom.available:
        lines.append(f"Prometheus:   unavailable ({prom.error})")
    else:
        rss_text = f"{prom.rss_mib:.1f} MiB" if prom.rss_mib is not None else "n/a"
        cpu_text = f"{prom.cpu_cores_1m:.4f} cores" if prom.cpu_cores_1m is not None else "n/a"
        lines.append(f"Prometheus:   API RSS {rss_text} | API CPU (1m rate) {cpu_text}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``profile_resources.py``."""
    parser = argparse.ArgumentParser(description="Profile CPU and memory usage for retail-ranker workloads.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    offline_parser = subparsers.add_parser("offline", help="Profile an offline pipeline or training command.")
    offline_parser.add_argument(
        "--target",
        choices=SUPPORTED_OFFLINE_TARGETS,
        default=None,
        help="Built-in pipeline target to run (defaults to 'training' when no custom command is given).",
    )
    offline_parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_OFFLINE_INTERVAL_SECONDS,
        help=f"Sampling interval in seconds (default: {DEFAULT_OFFLINE_INTERVAL_SECONDS}).",
    )
    offline_parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Optional custom command (pass after '--', e.g. -- ./venv/bin/python scripts/xlsx_to_parquet.py).",
    )

    serving_parser = subparsers.add_parser("serving", help="Inspect running Docker Compose + Prometheus metrics.")
    serving_parser.add_argument(
        "--prometheus-url",
        default=os.environ.get("PROMETHEUS_URL", DEFAULT_PROMETHEUS_URL),
        help=f"Prometheus base URL (default: {DEFAULT_PROMETHEUS_URL} or PROMETHEUS_URL env var).",
    )
    serving_parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SERVING_SAMPLES,
        help=f"Number of serving snapshots to collect (default: {DEFAULT_SERVING_SAMPLES}).",
    )
    serving_parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_SERVING_INTERVAL_SECONDS,
        help=f"Delay in seconds between serving snapshots (default: {DEFAULT_SERVING_INTERVAL_SECONDS}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline and serving resource profiling."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.mode == "offline":
            command = resolve_offline_command(target=args.target, custom_command=args.command)
            result = profile_offline_command(command, interval_seconds=args.interval)
            print(format_offline_summary(result))
            return result.exit_code

        snapshots = profile_serving_stack(
            prometheus_url=args.prometheus_url,
            samples=args.samples,
            interval_seconds=args.interval,
        )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for snapshot in snapshots:
        print(format_serving_snapshot(snapshot))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
