#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_BACKENDS = (
    "native_hip",
    "upstream_hipified",
    "pure_pytorch_hip",
    "compiled_cpu",
    "pure_pytorch_cpu",
)
# Backends built from the PATCHED sources: they must match the CPU reference.
# upstream_hipified is intentionally built from the vendored UNPATCHED upstream
# sources (benchmarks/baselines/upstream_hipified/vendor_upstream_source, which
# keep the unsigned 64-bit atomicMin z-buffer bug), so on negative-depth meshes
# it is EXPECTED to differ from the CPU reference and must not gate the exit code.
EXPECTED_TO_MATCH_CPU = (
    "native_hip",
    "pure_pytorch_hip",
    "compiled_cpu",
    "pure_pytorch_cpu",
)


def request_json(url: str, method: str = "GET", payload=None, timeout: float = 30.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_for_server(base_url: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            return request_json(f"{base_url}/system_stats", timeout=3.0)
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(0.5)
    raise RuntimeError(f"ComfyUI did not become ready in {timeout:.0f}s: {last_error}")


def history_duration_ms(history: dict) -> float | None:
    timestamps = []
    for message in history.get("status", {}).get("messages", []):
        if not isinstance(message, list) or len(message) != 2 or not isinstance(message[1], dict):
            continue
        timestamp = message[1].get("timestamp")
        if isinstance(timestamp, (int, float)):
            timestamps.append(float(timestamp))
    if len(timestamps) < 2:
        return None
    return timestamps[-1] - timestamps[0]


def run_workflow(base_url: str, workflow: dict, timeout: float) -> dict:
    client_id = str(uuid.uuid4())
    wall_started = time.perf_counter()
    queued = request_json(
        f"{base_url}/prompt",
        method="POST",
        payload={"prompt": workflow, "client_id": client_id},
        timeout=30.0,
    )
    prompt_id = queued["prompt_id"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        history_payload = request_json(f"{base_url}/history/{prompt_id}", timeout=10.0)
        if prompt_id in history_payload:
            history = history_payload[prompt_id]
            status = history.get("status", {})
            if status.get("completed"):
                output = history.get("outputs", {}).get("1", {})
                raw_metrics = output.get("rasterizer_benchmark", [])
                if not raw_metrics:
                    raise RuntimeError(f"Prompt {prompt_id} completed without benchmark metrics: {history}")
                metrics = json.loads(raw_metrics[0])
                metrics["prompt_id"] = prompt_id
                metrics["workflow_wall_ms"] = round((time.perf_counter() - wall_started) * 1000.0, 3)
                metrics["comfy_execution_ms"] = history_duration_ms(history)
                return metrics
            if status.get("status_str") == "error":
                raise RuntimeError(f"Prompt {prompt_id} failed: {history}")
        time.sleep(0.02)
    raise TimeoutError(f"Prompt {prompt_id} did not finish in {timeout:.0f}s")


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def summarize(samples: list[dict]) -> dict:
    kernel = [float(sample["kernel_ms"]) for sample in samples]
    workflow = [float(sample["workflow_wall_ms"]) for sample in samples]
    peak_values = [sample["peak_vram_mib"] for sample in samples if sample["peak_vram_mib"] is not None]
    return {
        "runs": len(samples),
        "kernel_median_ms": round(statistics.median(kernel), 6),
        "kernel_mean_ms": round(statistics.mean(kernel), 6),
        "kernel_min_ms": round(min(kernel), 6),
        "kernel_p95_ms": round(percentile(kernel, 0.95), 6),
        "kernel_stdev_ms": round(statistics.stdev(kernel), 6) if len(kernel) > 1 else 0.0,
        "workflow_wall_median_ms": round(statistics.median(workflow), 3),
        "peak_vram_mib_max": None if not peak_values else max(peak_values),
        "parity_pass": all(sample["parity_pass"] for sample in samples),
        "indices_hashes": sorted({sample["indices_sha256"] for sample in samples}),
        "barycentric_max_abs_cpu": max(sample["barycentric_max_abs_cpu"] for sample in samples),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Queue repeatable rasterizer workflows through the ComfyUI API")
    parser.add_argument("--url", default="http://127.0.0.1:8199")
    parser.add_argument("--workflow", type=Path, default=ROOT / "workflow_api.json")
    parser.add_argument("--backend", action="append", choices=DEFAULT_BACKENDS, dest="backends")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--mesh-size", type=int, default=64)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--workflow-timeout", type=float, default=300.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be positive and --warmup cannot be negative")

    base_url = args.url.rstrip("/")
    backends = args.backends or list(DEFAULT_BACKENDS)
    system_stats = wait_for_server(base_url, args.startup_timeout)
    workflow_template = json.loads(args.workflow.read_text(encoding="utf-8"))
    samples = {backend: [] for backend in backends}
    nonce = 0

    for backend in backends:
        for _ in range(args.warmup):
            workflow = json.loads(json.dumps(workflow_template))
            workflow["1"]["inputs"].update(
                backend=backend, mesh_size=args.mesh_size, resolution=args.resolution, nonce=nonce
            )
            nonce += 1
            run_workflow(base_url, workflow, args.workflow_timeout)

    schedule = [backend for _ in range(args.runs) for backend in backends]
    random.Random(args.seed).shuffle(schedule)
    for index, backend in enumerate(schedule, start=1):
        workflow = json.loads(json.dumps(workflow_template))
        workflow["1"]["inputs"].update(
            backend=backend, mesh_size=args.mesh_size, resolution=args.resolution, nonce=nonce
        )
        nonce += 1
        sample = run_workflow(base_url, workflow, args.workflow_timeout)
        sample["sequence"] = index
        samples[backend].append(sample)
        print(
            f"[{index:02d}/{len(schedule):02d}] {backend:22s} "
            f"kernel={sample['kernel_ms']:.3f} ms parity={sample['parity_pass']}"
        )

    summaries = {backend: summarize(backend_samples) for backend, backend_samples in samples.items()}
    native_median = summaries.get("native_hip", {}).get("kernel_median_ms")
    speedups = {}
    if native_median:
        for baseline in ("compiled_cpu", "pure_pytorch_cpu", "pure_pytorch_hip", "upstream_hipified"):
            if baseline in summaries:
                speedups[f"native_hip_vs_{baseline}"] = round(
                    summaries[baseline]["kernel_median_ms"] / native_median, 3
                )

    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": {
            "runs": args.runs,
            "warmup_runs": args.warmup,
            "mesh_size": args.mesh_size,
            "mesh_vertices": args.mesh_size**2,
            "mesh_faces": 2 * (args.mesh_size - 1) ** 2,
            "resolution": args.resolution,
            "seed": args.seed,
            "backends": backends,
        },
        "system_stats": system_stats,
        "summaries": summaries,
        "speedups": speedups,
        "samples": samples,
    }
    output = args.output or ROOT / "results" / f"comfyui-rasterizer-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {output}")
    print(json.dumps({"summaries": summaries, "speedups": speedups}, indent=2))
    parity_backends = [name for name in summaries if name in EXPECTED_TO_MATCH_CPU]
    return 0 if all(summaries[name]["parity_pass"] for name in parity_backends) else 2


if __name__ == "__main__":
    raise SystemExit(main())
