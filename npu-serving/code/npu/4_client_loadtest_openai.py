"""AI-assisted (Claude Code orchestration: Codex builder): OpenAI-compatible streaming load test."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RequestResult:
    ttft_ms: float | None
    latency_ms: float
    output_tokens: int
    token_source: str
    preview: str
    error: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure a streaming OpenAI chat-completions endpoint.")
    parser.add_argument("--base-url", required=True, help="Loopback tunnel base URL; never written to output.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--sdk", required=True)
    parser.add_argument("--device", default="RNGD (one device)")
    parser.add_argument("--date", default="2026-12-06")
    parser.add_argument("--prompt", default="Explain edge AI in one short sentence.")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def stream_request(args: argparse.Namespace, request_index: int) -> RequestResult:
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": args.seed + request_index,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_token_at: float | None = None
    text_parts: list[str] = []
    nonempty_chunks = 0
    usage_tokens: int | None = None
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event: dict[str, Any] = json.loads(data)
                usage = event.get("usage") or {}
                if usage.get("completion_tokens") is not None:
                    usage_tokens = int(usage["completion_tokens"])
                choices = event.get("choices") or []
                content = ((choices[0].get("delta") or {}).get("content") if choices else None)
                if content:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    nonempty_chunks += 1
                    text_parts.append(str(content))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000
        return RequestResult(None, elapsed_ms, 0, "none", "", f"{type(exc).__name__}: {exc}")

    finished = time.perf_counter()
    tokens = usage_tokens if usage_tokens is not None else nonempty_chunks
    source = "server_usage" if usage_tokens is not None else "nonempty_stream_chunk_count"
    preview = "".join(text_parts).replace("\n", " ")[:120]
    return RequestResult(
        None if first_token_at is None else (first_token_at - started) * 1000,
        (finished - started) * 1000,
        tokens,
        source,
        preview,
        "",
    )


def run_level(args: argparse.Namespace, concurrency: int) -> tuple[dict[str, object], list[RequestResult]]:
    wall_started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda i: stream_request(args, i), range(args.requests)))
    wall_seconds = time.perf_counter() - wall_started
    successful = [result for result in results if not result.error]
    ttfts = [result.ttft_ms for result in successful if result.ttft_ms is not None]
    latencies = [result.latency_ms for result in successful]
    total_tokens = sum(result.output_tokens for result in successful)
    errors = [result.error for result in results if result.error]
    sources = sorted({result.token_source for result in successful})
    row: dict[str, object] = {
        "date": args.date,
        "device": args.device,
        "sdk": args.sdk,
        "model": args.model,
        "concurrency": concurrency,
        "n_requests": args.requests,
        "max_tokens": args.max_tokens,
        "prompt_tokens(or desc)": f"fixed prompt, {len(args.prompt)} chars",
        "ttft_ms_p50": "" if not ttfts else f"{statistics.median(ttfts):.3f}",
        "latency_ms_p50": "" if not latencies else f"{statistics.median(latencies):.3f}",
        "latency_ms_p95": "" if not latencies else f"{percentile(latencies, 0.95):.3f}",
        "output_tokens_total": total_tokens,
        "tokens_per_s_total": "" if wall_seconds <= 0 else f"{total_tokens / wall_seconds:.3f}",
        "errors": " | ".join(errors),
    }
    print(
        json.dumps(
            {
                "concurrency": concurrency,
                "successful": len(successful),
                "failed": len(errors),
                "token_count_method": sources,
                "single_response_preview": successful[0].preview if successful else "",
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return row, results


def main() -> int:
    args = parse_args()
    if args.requests < 1 or any(level < 1 for level in args.concurrency):
        raise SystemExit("requests and concurrency must be positive")
    rows = [run_level(args, level)[0] for level in args.concurrency]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return 1 if any(row["errors"] for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
