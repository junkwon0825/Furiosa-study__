"""Mask R-CNN 헤드를 6개 클래스로 교체하고 합성 도형으로 몇 step만 검증한다.

발표의 실제 80 epoch 파인튜닝을 재현하는 코드가 아니다. 발표에 사용한 데이터와
클래스 정의를 알 수 없으므로, 사각형/원 합성 데이터로 모델 연결과 loss 역전파만
확인하는 구조 smoke test다. mAP 또는 정확도는 계산하지 않는다.
"""

from __future__ import annotations

import argparse
import math

import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from runtime_utils import run_logged


def synthetic_sample(
    index: int, size: int, num_classes: int, device: torch.device
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """배경 위에 사각형 또는 원 하나를 그린 결정적 합성 샘플을 만든다."""

    yy, xx = torch.meshgrid(
        torch.arange(size, device=device),
        torch.arange(size, device=device),
        indexing="ij",
    )
    if index % 2 == 0:
        x1, y1 = 18 + index, 22
        x2, y2 = min(size - 12, 82 + index), min(size - 10, 92)
        mask = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
    else:
        cx, cy, radius = size // 2 + index, size // 2, max(10, size // 4)
        mask = (xx - cx).square() + (yy - cy).square() <= radius**2
        positions = mask.nonzero()
        y1, x1 = positions.min(dim=0).values.tolist()
        y2, x2 = positions.max(dim=0).values.tolist()
    image = torch.zeros((3, size, size), dtype=torch.float32, device=device)
    image[0][mask] = 0.85
    image[1][mask] = 0.35 + 0.1 * (index % 2)
    image[2][mask] = 0.15
    image += torch.rand_like(image) * 0.02
    label = 1 + index % (num_classes - 1)
    target = {
        "boxes": torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32, device=device),
        "labels": torch.tensor([label], dtype=torch.int64, device=device),
        "masks": mask.to(torch.uint8).unsqueeze(0),
        "image_id": torch.tensor([index], dtype=torch.int64, device=device),
        "area": torch.tensor(
            [float((x2 - x1) * (y2 - y1))], dtype=torch.float32, device=device
        ),
        "iscrowd": torch.zeros(1, dtype=torch.int64, device=device),
    }
    return image, target


def build_model(num_classes: int, image_size: int) -> torch.nn.Module:
    model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        min_size=image_size,
        max_size=image_size,
        box_detections_per_img=20,
    )
    box_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_features, num_classes)
    mask_in = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_in, 256, num_classes)

    # smoke test 메모리와 시간을 줄이되, 교체한 두 predictor는 실제로 AdamW로 갱신한다.
    for parameter in model.parameters():
        parameter.requires_grad = False
    for predictor in (model.roi_heads.box_predictor, model.roi_heads.mask_predictor):
        for parameter in predictor.parameters():
            parameter.requires_grad = True
    return model


def execute(args: argparse.Namespace) -> None:
    if args.num_classes < 2:
        raise ValueError("num_classes는 배경을 포함하므로 2 이상이어야 합니다.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("구조 smoke test: 발표의 80 epoch 실험 재현이 아닙니다.")
    print("합성 사각형/원으로 loss와 역전파만 확인하며 mAP/정확도는 계산하지 않습니다.")
    print(f"device={device}, num_classes={args.num_classes}, steps={args.steps}")
    model = build_model(args.num_classes, args.image_size).to(device).train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=1e-4)
    print(f"trainable_parameters={sum(parameter.numel() for parameter in trainable)}")
    losses: list[float] = []
    for step in range(args.steps):
        image, target = synthetic_sample(step, args.image_size, args.num_classes, device)
        loss_dict = model([image], [target])
        total_loss = sum(loss_dict.values())
        if not math.isfinite(float(total_loss.detach())):
            raise RuntimeError(f"비정상 loss: {float(total_loss.detach())}")
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()
        value = float(total_loss.detach())
        losses.append(value)
        components = ", ".join(
            f"{name}={float(loss.detach()):.6f}" for name, loss in loss_dict.items()
        )
        print(f"step={step + 1}/{args.steps}, total_loss={value:.6f}, {components}")
    print(f"loss_sequence={[round(value, 6) for value in losses]}")
    print("SMOKE_TEST=PASS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="난수 시드")
    parser.add_argument("--num-classes", type=int, default=6, help="배경 포함 클래스 수")
    parser.add_argument("--steps", type=int, default=3, help="smoke test 최적화 step 수")
    parser.add_argument("--image-size", type=int, default=128, help="합성 이미지 한 변 크기")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(run_logged(__file__, arguments.seed, lambda: execute(arguments)))
