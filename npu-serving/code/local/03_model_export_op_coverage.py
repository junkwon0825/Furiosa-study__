"""AI-assisted (Claude Code orchestration: Codex builder)

Inventory exported operators for random ResNet18 and Transformer models.
This is a local PC analysis, not NPU performance or a claim of NPU support.
"""

from __future__ import annotations

import argparse
import collections
import random
import tempfile
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18


NOTICE = "This is a local PC (CPU/GPU) analysis, not NPU performance."


class SmallTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.0
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.encoder(inputs)


def load_supported(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def aten_inventory(model: nn.Module, example: torch.Tensor) -> collections.Counter[str]:
    exported = torch.export.export(model.eval(), (example,))
    return collections.Counter(
        str(node.target) for node in exported.graph_module.graph.nodes if node.op == "call_function"
    )


def onnx_inventory(model: nn.Module, example: torch.Tensor) -> collections.Counter[str]:
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("ONNX inventory requested, but the onnx package is not installed") from exc
    with tempfile.TemporaryDirectory(prefix="local_export_") as directory:
        output = Path(directory) / "temporary_model.onnx"
        torch.onnx.export(model.eval(), example, output, opset_version=18, dynamo=False)
        graph = onnx.load(output).graph
        return collections.Counter(node.op_type for node in graph.node)


def show_inventory(
    model_name: str,
    kind: str,
    inventory: collections.Counter[str],
    supported: set[str] | None,
) -> None:
    print(f"\n[{model_name}] {kind} operator inventory")
    for operator, count in sorted(inventory.items()):
        print(f"{operator}\t{count}")
    if supported is not None:
        candidates = sorted(set(inventory) - supported)
        print("Unsupported-op candidates against the user-provided list:")
        print("\n".join(candidates) if candidates else "(none)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supported-file", type=Path)
    parser.add_argument("--onnx", action="store_true", help="Also attempt temporary ONNX export")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    supported = load_supported(args.supported_file)
    models = {
        "resnet18-random": (resnet18(weights=None), torch.randn(1, 3, 224, 224)),
        "small-transformer-random": (SmallTransformer(), torch.randn(1, 8, 32)),
    }
    print(NOTICE)
    if supported is None:
        print("No support list supplied; reporting inventory only (no support claim).")
    for name, (model, example) in models.items():
        show_inventory(name, "ATen", aten_inventory(model, example), supported)
        if args.onnx:
            try:
                show_inventory(name, "ONNX", onnx_inventory(model, example), supported)
            except Exception as exc:  # export errors are reported without hiding ATen results
                print(f"[{name}] ONNX export not completed: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
