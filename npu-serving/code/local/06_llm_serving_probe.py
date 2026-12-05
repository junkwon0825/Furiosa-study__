"""AI-assisted (Claude Code orchestration: Codex builder)

Probe a running local Ollama instance for TTFT and total response latency.
This is a local PC measurement, not NPU performance.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


NOTICE = "This is a local PC (CPU/GPU) measurement, not NPU performance."
DEFAULT_BASE_URL = "http://127.0.0.1:11434"


def get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def generate_once(base_url: str, model: str, prompt: str, timeout: float) -> dict[str, object]:
    payload = json.dumps({"model": model, "prompt": prompt, "stream": True}).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    ttft_ms: float | None = None
    final: dict = {}
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw_line in response:
            event = json.loads(raw_line)
            if event.get("response") and ttft_ms is None:
                ttft_ms = (time.perf_counter() - started) * 1000.0
            if event.get("done"):
                final = event
    return {
        "ttft_ms": ttft_ms,
        "total_ms": (time.perf_counter() - started) * 1000.0,
        "eval_count": final.get("eval_count"),
        "prompt_eval_count": final.get("prompt_eval_count"),
    }


def write_results(out: Path, rows: list[dict[str, object]]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out.with_suffix(".csv")
    md_path = out.with_suffix(".md")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# Local Ollama serving probe\n\n> {NOTICE}\n\n")
        handle.write("| " + " | ".join(rows[0]) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(rows[0])) + " |\n")
        for row in rows:
            handle.write("| " + " | ".join(str(value) for value in row.values()) + " |\n")
    print(f"Wrote {os.path.relpath(csv_path)} and {os.path.relpath(md_path)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", help="Model name; defaults to qwen2.5:7b if present, otherwise first local model")
    parser.add_argument("--prompt", default="한 문장으로 인공지능을 설명해 주세요.")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42, help="Reserved; Ollama model options are not changed")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parents[2] / "experiments" / "local_llm_probe",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.iterations < 1 or args.timeout <= 0:
        raise SystemExit("iterations and timeout must be positive")
    print(NOTICE)
    try:
        tags = get_json(f"{args.base_url}/api/tags", min(args.timeout, 3.0))
        version = get_json(f"{args.base_url}/api/version", min(args.timeout, 3.0)).get("version", "unknown")
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"Not run: local Ollama is unavailable ({type(exc).__name__})")
        return 0
    names = [item.get("name") for item in tags.get("models", []) if item.get("name")]
    if not names:
        print("Not run: local Ollama has no installed models")
        return 0
    model = args.model or ("qwen2.5:7b" if "qwen2.5:7b" in names else names[0])
    if model not in names:
        print(f"Not run: requested model is not installed (available model count: {len(names)})")
        return 0
    measured_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    rows: list[dict[str, object]] = []
    for iteration in range(1, args.iterations + 1):
        measurement = generate_once(args.base_url, model, args.prompt, args.timeout)
        row = {
            "notice": NOTICE,
            "measured_at": measured_at,
            "device": "local Ollama backend (device not asserted)",
            "sdk_version": f"Ollama {version}",
            "model": model,
            "input": f"iteration={iteration};prompt_chars={len(args.prompt)};stream=true",
            **measurement,
        }
        rows.append(row)
        print(row)
    write_results(args.out, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
