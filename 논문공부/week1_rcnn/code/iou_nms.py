"""IoU와 NMS를 직접 구현하고 torchvision 기준 구현과 일치하는지 검증한다."""

from __future__ import annotations

import argparse

import torch
from torchvision.ops import box_iou, nms

from runtime_utils import run_logged


def pairwise_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """두 xyxy 박스 집합의 모든 쌍에 대해 IoU를 계산한다."""

    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection_wh = (bottom_right - top_left).clamp(min=0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (
        boxes1[:, 3] - boxes1[:, 1]
    ).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (
        boxes2[:, 3] - boxes2[:, 1]
    ).clamp(min=0)
    union = area1[:, None] + area2[None, :] - intersection
    return torch.where(union > 0, intersection / union, torch.zeros_like(union))


def manual_nms(
    boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float
) -> torch.Tensor:
    """점수 정렬→최고점 유지→겹치는 박스 제거를 반복한다."""

    order = torch.argsort(scores, descending=True, stable=True)
    kept: list[torch.Tensor] = []
    while order.numel() > 0:
        current = order[0]
        kept.append(current)
        if order.numel() == 1:
            break
        remaining = order[1:]
        overlaps = pairwise_iou(boxes[current].unsqueeze(0), boxes[remaining])[0]
        order = remaining[overlaps <= iou_threshold]
    if not kept:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    return torch.stack(kept)


def random_boxes(count: int) -> torch.Tensor:
    points = torch.rand(count, 4) * 100
    xy1 = torch.minimum(points[:, :2], points[:, 2:])
    xy2 = torch.maximum(points[:, :2], points[:, 2:]) + 0.1
    return torch.cat((xy1, xy2), dim=1)


def execute(args: argparse.Namespace) -> None:
    boxes1 = random_boxes(args.boxes)
    boxes2 = random_boxes(max(1, args.boxes // 2))
    scores = torch.rand(args.boxes)
    ours_iou = pairwise_iou(boxes1, boxes2)
    reference_iou = box_iou(boxes1, boxes2)
    max_error = (ours_iou - reference_iou).abs().max().item()

    ours_keep = manual_nms(boxes1, scores, args.iou_threshold)
    reference_keep = nms(boxes1, scores, args.iou_threshold)
    nms_equal = torch.equal(ours_keep, reference_keep)

    print(f"boxes={args.boxes}, iou_threshold={args.iou_threshold:.2f}")
    print(f"IoU 최대 절대 오차={max_error:.10f}")
    print(f"manual NMS keep={ours_keep.tolist()}")
    print(f"torchvision NMS keep={reference_keep.tolist()}")
    print(f"NMS 인덱스 일치={nms_equal}")
    if args.selftest:
        torch.testing.assert_close(ours_iou, reference_iou, atol=1e-7, rtol=1e-6)
        if not nms_equal:
            raise AssertionError("직접 구현한 NMS가 torchvision.ops.nms와 다릅니다.")
        print("SELFTEST=PASS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="난수 시드")
    parser.add_argument("--boxes", type=int, default=24, help="무작위 박스 수")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument(
        "--selftest", action="store_true", help="torchvision 결과와 일치 여부를 단언"
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(run_logged(__file__, arguments.seed, lambda: execute(arguments)))
