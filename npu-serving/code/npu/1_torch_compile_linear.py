"""AI-assisted (Claude Code orchestration: Codex builder): Furiosa torch Linear smoke test."""

from __future__ import annotations

import argparse
import json
import sys

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Linear(16->8) with Furiosa eager and torch.compile, then compare with CPU."
    )
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)

    try:
        import furiosa.torch as furiosa_torch
    except Exception as exc:  # preserve the SDK's original failure text in the run log
        print(f"IMPORT_ERROR={type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    cpu_model = torch.nn.Linear(16, 8).eval()
    cpu_input = torch.randn(1, 16)
    with torch.inference_mode():
        cpu_output = cpu_model(cpu_input)

    device = torch.device("furiosa:0")
    npu_model = torch.nn.Linear(16, 8).eval()
    npu_model.load_state_dict(cpu_model.state_dict())
    npu_model = npu_model.to(device)
    npu_input = cpu_input.to(device)

    with torch.inference_mode():
        eager_output = npu_model(npu_input).cpu()
        compiled_model = torch.compile(npu_model, backend=furiosa_torch.backend)
        compiled_output = compiled_model(npu_input).cpu()

    result = {
        "seed": args.seed,
        "shape": list(compiled_output.shape),
        "eager_cpu_max_abs_error": float((eager_output - cpu_output).abs().max()),
        "compiled_cpu_max_abs_error": float((compiled_output - cpu_output).abs().max()),
        "eager_matches_cpu": bool(torch.allclose(eager_output, cpu_output, atol=args.atol, rtol=args.rtol)),
        "compiled_matches_cpu": bool(
            torch.allclose(compiled_output, cpu_output, atol=args.atol, rtol=args.rtol)
        ),
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if result["eager_matches_cpu"] and result["compiled_matches_cpu"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
