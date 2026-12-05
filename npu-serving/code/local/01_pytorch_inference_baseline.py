"""AI-assisted (Claude Code orchestration: Codex builder)

Measure local CPU/GPU inference latency for randomly initialized models.
This is a local PC measurement, not NPU performance.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from typing import Callable

import torch
from torch import nn
from torchvision.models import resnet18


NOTICE = "This is a local PC (CPU/GPU) measurement, not NPU performance."


class SmallMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("values must not be empty")
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(
    model: nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(inputs)
        synchronize(device)
        latencies_ms: list[float] = []
        for _ in range(iterations):
            synchronize(device)
            started = time.perf_counter()
            model(inputs)
            synchronize(device)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
    return {
        "mean_ms": statistics.fmean(latencies_ms),
        "p50_ms": percentile(latencies_ms, 0.50),
        "p95_ms": percentile(latencies_ms, 0.95),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", choices=("all", "resnet18", "mlp"), default="all")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.warmup < 0 or args.iterations < 1:
        raise SystemExit("batch-size/iterations must be positive and warmup non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    factories: dict[str, Callable[[], tuple[nn.Module, torch.Tensor]]] = {
        "resnet18": lambda: (
            resnet18(weights=None),
            torch.randn(args.batch_size, 3, 224, 224),
        ),
        "mlp": lambda: (SmallMLP(), torch.randn(args.batch_size, 784)),
    }

    print(NOTICE)
    selected = factories if args.model == "all" else {args.model: factories[args.model]}
    for name, factory in selected.items():
        model, inputs = factory()
        model = model.to(device)
        inputs = inputs.to(device)
        result = measure(model, inputs, device, args.warmup, args.iterations)
        print(json.dumps({"model": name, "device": args.device, **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
