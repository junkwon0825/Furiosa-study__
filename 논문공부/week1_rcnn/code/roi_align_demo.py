"""RoI Pooling의 양자화 오차와 RoI Align의 쌍선형 보간을 수치로 비교한다."""

from __future__ import annotations

import argparse

import torch
from torchvision.ops import roi_align, roi_pool

from runtime_utils import run_logged


def slide_bilinear_example() -> float:
    values = (1.0, 3.0, 5.0, 7.0)
    top = values[0] * 0.5 + values[1] * 0.5
    bottom = values[2] * 0.5 + values[3] * 0.5
    return top * 0.5 + bottom * 0.5


def execute(args: argparse.Namespace) -> None:
    bilinear = slide_bilinear_example()
    rounded = (round(2.4), round(3.7))
    bin_width = 10.0 / 7.0
    print(f"슬라이드 쌍선형 보간 결과={bilinear:.1f}")
    print(f"RoI 시작 좌표 (2.4, 3.7) 반올림=({rounded[0]}, {rounded[1]})")
    print(f"폭 10px / 7 bins={bin_width:.6f}px (정수화하면 1px/2px bin 혼재)")

    y, x = torch.meshgrid(
        torch.arange(16, dtype=torch.float32),
        torch.arange(16, dtype=torch.float32),
        indexing="ij",
    )
    feature = (x + 2.0 * y).unsqueeze(0).unsqueeze(0)
    base = torch.tensor([[0.0, 2.4, 3.7, 12.4, 13.7]], dtype=torch.float32)
    moved = base.clone()
    moved[:, 1:] += args.shift

    def compare(operator: object) -> tuple[torch.Tensor, torch.Tensor, float]:
        first = operator(feature, base, output_size=(args.output_size, args.output_size))
        second = operator(feature, moved, output_size=(args.output_size, args.output_size))
        delta = (second - first).abs().mean().item()
        return first, second, delta

    pool_a, pool_b, pool_delta = compare(roi_pool)
    align_a, align_b, align_delta = compare(
        lambda feat, rois, output_size: roi_align(
            feat,
            rois,
            output_size=output_size,
            spatial_scale=1.0,
            sampling_ratio=2,
            aligned=True,
        )
    )
    print(f"소수 RoI 이동량={args.shift:.3f}px")
    print(f"RoI Pooling 평균 절대 출력 변화량={pool_delta:.6f}")
    print(f"RoI Align 평균 절대 출력 변화량={align_delta:.6f}")
    print(f"RoI Pooling 출력 동일={torch.equal(pool_a, pool_b)}")
    print(f"RoI Align 출력 동일={torch.equal(align_a, align_b)}")

    if abs(bilinear - 4.0) > 1e-7:
        raise AssertionError("슬라이드 쌍선형 보간 예제가 4.0이 아닙니다.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="난수 시드")
    parser.add_argument("--shift", type=float, default=0.2, help="RoI 이동량(px)")
    parser.add_argument("--output-size", type=int, default=7, help="출력 한 변 크기")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(run_logged(__file__, arguments.seed, lambda: execute(arguments)))
