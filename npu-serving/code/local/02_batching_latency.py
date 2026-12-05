"""AI-assisted (Claude Code orchestration: Codex builder)

Sweep ResNet18 batch sizes on a local CPU/GPU and write CSV/Markdown results.
This is a local PC measurement, not NPU performance.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import random
import statistics
import time
from pathlib import Path

import torch
from torchvision.models import resnet18


NOTICE = "This is a local PC (CPU/GPU) measurement, not NPU performance."


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batches", default="1,2,4,8,16,32")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parents[2] / "experiments" / "local_batching_latency",
        help="Output path prefix (without .csv/.md)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    batches = [int(item) for item in args.batches.split(",")]
    if not batches or any(batch < 1 for batch in batches):
        raise SystemExit("all batch sizes must be positive")
    if args.iterations < 1 or args.warmup < 0:
        raise SystemExit("iterations must be positive and warmup non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = resnet18(weights=None).eval().to(device)
    measured_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    rows: list[dict[str, object]] = []
    print(NOTICE)
    with torch.no_grad():
        for batch in batches:
            inputs = torch.randn(batch, 3, 224, 224, device=device)
            for _ in range(args.warmup):
                model(inputs)
            sync(device)
            latencies: list[float] = []
            for _ in range(args.iterations):
                sync(device)
                started = time.perf_counter()
                model(inputs)
                sync(device)
                latencies.append((time.perf_counter() - started) * 1000.0)
            mean_ms = statistics.fmean(latencies)
            row = {
                "notice": NOTICE,
                "measured_at": measured_at,
                "device": device_name,
                "sdk_version": f"torch {torch.__version__}",
                "model": "resnet18-random",
                "input": f"batch={batch};shape=3x224x224;warmup={args.warmup};iterations={args.iterations}",
                "batch_size": batch,
                "mean_ms": round(mean_ms, 4),
                "p50_ms": round(percentile(latencies, 0.50), 4),
                "p95_ms": round(percentile(latencies, 0.95), 4),
                "images_per_second": round(batch * 1000.0 / mean_ms, 4),
            }
            rows.append(row)
            print(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.out.with_suffix(".csv")
    md_path = args.out.with_suffix(".md")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    columns = list(rows[0])
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# Local batching latency\n\n> {NOTICE}\n\n")
        handle.write("| " + " | ".join(columns) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(columns)) + " |\n")
        for row in rows:
            handle.write("| " + " | ".join(str(row[column]) for column in columns) + " |\n")
    print(f"Wrote {os.path.relpath(csv_path)} and {os.path.relpath(md_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
