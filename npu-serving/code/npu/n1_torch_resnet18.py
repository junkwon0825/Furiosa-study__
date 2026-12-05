"""AI-assisted (Claude Code orchestration: Codex builder): Furiosa torch ResNet18 compile test."""

from __future__ import annotations

import argparse
import json
import sys

import torch
from torchvision.models import resnet18


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile and run an untrained ResNet18 on Furiosa to reproduce unsupported operators."
    )
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)

    try:
        import furiosa.torch as furiosa_torch
    except Exception as exc:
        print(f"IMPORT_ERROR={type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    device = torch.device("furiosa:0")
    model = resnet18(weights=None).eval().to(device)
    sample = torch.randn(1, 3, args.image_size, args.image_size, device=device)

    try:
        compiled_model = torch.compile(model, backend=furiosa_torch.backend)
        with torch.inference_mode():
            output = compiled_model(sample).cpu()
    except Exception as exc:  # the exact compiler error is the intended experimental output
        print(f"COMPILE_OR_RUN_ERROR={type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


    print(json.dumps({"seed": args.seed, "output_shape": list(output.shape)}, sort_keys=True))
    print("HISTORICAL_BATCHNORM_ERROR_REPRODUCED=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
