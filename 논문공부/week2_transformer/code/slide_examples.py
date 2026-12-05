"""Transformer 슬라이드의 attention, mask, learning-rate, PE 수치를 재현한다."""

from __future__ import annotations

import argparse
import math
import platform
import random

import torch

from transformer import PositionalEncoding


def fmt(values: torch.Tensor, digits: int = 3) -> list[float]:
    return [round(x, digits) for x in values.detach().cpu().flatten().tolist()]


def main() -> None:
    parser = argparse.ArgumentParser(description="슬라이드의 Transformer 수치 예제 재현")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"python={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"gpu={gpu}")
    print(f"seed={args.seed}")

    dots = torch.tensor([1.2, 2.6, 1.9])
    print(f"example_1_scaled={fmt(dots / math.sqrt(2))}")
    print(f"example_1_softmax={fmt(torch.softmax(dots / math.sqrt(2), dim=0))}")

    scores = torch.tensor([8.0, 4.0, 0.0])
    print(f"example_2_unscaled={fmt(torch.softmax(scores, dim=0))}")
    print(f"example_2_scaled={fmt(torch.softmax(scores / math.sqrt(64), dim=0))}")

    matrix = torch.tensor([[2.1, 0.4, 1.3], [0.9, 1.8, 0.6], [1.1, 2.2, 1.5]])
    additive_mask = torch.triu(torch.full_like(matrix, float("-inf")), diagonal=1)
    masked = torch.softmax(matrix + additive_mask, dim=-1)
    print(f"example_3_masked_softmax={[fmt(row, 2) for row in masked]}")

    steps = torch.arange(1, 20001, dtype=torch.float64)
    rates = 512 ** -0.5 * torch.minimum(steps ** -0.5, steps * 4000 ** -1.5)
    peak = int(torch.argmax(rates).item())
    print(f"example_4_peak_step={peak + 1}")
    print(f"example_4_peak_lr={rates[peak].item():.7f}")

    pe_module = PositionalEncoding(d_model=16, max_len=40, dropout=0.0)
    pe = pe_module.pe[0]
    print(f"pe_shape={tuple(pe.shape)}")
    print(f"pe_min={pe.min().item():.6f} pe_max={pe.max().item():.6f}")
    print(f"pe_first_row={fmt(pe[0], 3)}")
    print(f"pe_last_row={fmt(pe[-1], 3)}")


if __name__ == "__main__":
    main()
