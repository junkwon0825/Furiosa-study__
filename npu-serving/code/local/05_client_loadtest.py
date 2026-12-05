"""AI-assisted (Claude Code orchestration: Codex builder)

Load-test an arbitrary HTTP endpoint and write aggregate CSV/Markdown results.
This is a local PC client measurement, not NPU performance.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


NOTICE = "This is a local PC (CPU/GPU) measurement, not NPU performance."


@dataclass
class RequestResult:
    success: bool
    latency_ms: float
    ttft_ms: float | None = None
    status_code: int | None = None
    error: str | None = None


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def calculate_statistics(results: list[RequestResult], wall_seconds: float) -> dict[str, float | int]:
    latencies = [item.latency_ms for item in results]
    ttfts = [item.ttft_ms for item in results if item.ttft_ms is not None]
    successes = sum(item.success for item in results)
    return {
        "requests": len(results),
        "successes": successes,
        "failures": len(results) - successes,
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
        "ttft_p50_ms": percentile(ttfts, 0.50),
        "requests_per_second": len(results) / wall_seconds if wall_seconds > 0 else math.nan,
    }


def parse_json_body(value: str | None) -> Any:
    if value is None:
        return None
    candidate = Path(value)
    text = candidate.read_text(encoding="utf-8") if candidate.is_file() else value
    return json.loads(text)


def parse_headers(values: list[str]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for value in values:
        if ":" not in value:
            raise ValueError(f"header must use K:V form: {value!r}")
        key, item = value.split(":", 1)
        headers[key.strip()] = item.strip()
    return headers


async def perform_request(client, args: argparse.Namespace, body: Any) -> RequestResult:
    started = time.perf_counter()
    try:
        if args.stream:
            ttft_ms: float | None = None
            async with client.stream(args.method, args.url, json=body) as response:
                async for line in response.aiter_lines():
                    if line.strip() and ttft_ms is None:
                        ttft_ms = (time.perf_counter() - started) * 1000.0
            latency = (time.perf_counter() - started) * 1000.0
            return RequestResult(response.is_success, latency, ttft_ms, response.status_code)
        response = await client.request(args.method, args.url, json=body)
        latency = (time.perf_counter() - started) * 1000.0
        return RequestResult(response.is_success, latency, status_code=response.status_code)
    except Exception as exc:
        return RequestResult(False, (time.perf_counter() - started) * 1000.0, error=f"{type(exc).__name__}: {exc}")


async def run_load(args: argparse.Namespace, body: Any, headers: dict[str, str]) -> tuple[list[RequestResult], float]:
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError("httpx is required for the load-test client") from exc
    queue: asyncio.Queue[int] = asyncio.Queue()
    for index in range(args.requests):
        queue.put_nowait(index)
    results: list[RequestResult] = []
    async with httpx.AsyncClient(headers=headers, timeout=args.timeout) as client:
        async def worker() -> None:
            while True:
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                results.append(await perform_request(client, args, body))
                queue.task_done()

        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(min(args.concurrency, args.requests))))
        wall_seconds = time.perf_counter() - started
    return results, wall_seconds


def output_paths(out: Path) -> tuple[Path, Path]:
    base = out.with_suffix("") if out.suffix.lower() in {".csv", ".md"} else out
    return base.with_suffix(".csv"), base.with_suffix(".md")


def write_results(args: argparse.Namespace, stats: dict[str, Any]) -> tuple[Path, Path]:
    csv_path, md_path = output_paths(args.out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "notice": NOTICE,
        "measured_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": "local Windows PC",
        "sdk_version": f"Python {platform.python_version()}",
        "model": args.label,
        "input": f"method={args.method};concurrency={args.concurrency};stream={args.stream};timeout={args.timeout}",
        **stats,
    }
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# HTTP load-test result\n\n> {NOTICE}\n\n")
        handle.write("| " + " | ".join(row) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(row)) + " |\n")
        handle.write("| " + " | ".join(str(value) for value in row.values()) + " |\n")
    return csv_path, md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--method", default="POST")
    parser.add_argument("--json-body", help="JSON string or path to a JSON file")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--header", action="append", default=[], metavar="K:V")
    parser.add_argument("--stream", action="store_true", help="Measure first non-empty SSE/stream line as TTFT")
    parser.add_argument("--label", default="unspecified-http-endpoint")
    parser.add_argument("--seed", type=int, default=42, help="Reserved for reproducible caller inputs")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parents[2] / "experiments" / "local_loadtest",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.method = args.method.upper()
    if args.concurrency < 1 or args.requests < 1 or args.timeout <= 0:
        raise SystemExit("concurrency/requests/timeout must be positive")
    body = parse_json_body(args.json_body)
    headers = parse_headers(args.header)
    print(NOTICE)
    results, wall_seconds = asyncio.run(run_load(args, body, headers))
    stats = calculate_statistics(results, wall_seconds)
    csv_path, md_path = write_results(args, stats)
    print(json.dumps(stats, sort_keys=True))
    errors = [item.error for item in results if item.error]
    if errors:
        print(f"First request error: {errors[0]}")
    print(f"Wrote {csv_path} and {md_path}")
    return 0 if stats["failures"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
