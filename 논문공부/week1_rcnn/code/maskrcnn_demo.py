"""COCO 사전학습 Mask R-CNN으로 공개 이미지를 추론하고 마스크를 겹쳐 저장한다."""

from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.transforms.functional import pil_to_tensor

from runtime_utils import run_logged

DEFAULT_IMAGE_URL = "https://github.com/pytorch/vision/raw/main/gallery/assets/dog1.jpg"
CACHE_ROOT = Path(os.environ.get("PAPER_STUDY_CACHE", Path.home() / ".cache" / "paper-study"))


def resolve_image(image_arg: str | None) -> Path:
    if image_arg:
        path = Path(image_arg).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {path}")
        return path
    sample_dir = CACHE_ROOT / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / "torchvision_dog1.jpg"
    if not path.exists():
        print(f"공개 샘플 다운로드={DEFAULT_IMAGE_URL}")
        urllib.request.urlretrieve(DEFAULT_IMAGE_URL, path)
    return path


def overlay_predictions(
    image: Image.Image,
    prediction: dict[str, torch.Tensor],
    categories: list[str],
    threshold: float,
) -> tuple[Image.Image, int]:
    base = image.convert("RGBA")
    colors = [(255, 64, 64), (64, 180, 255), (80, 220, 120), (255, 190, 60)]
    selected = (prediction["scores"] >= threshold).nonzero().flatten()
    for rank, index in enumerate(selected.tolist()):
        color = colors[rank % len(colors)]
        mask = prediction["masks"][index, 0] >= 0.5
        alpha = torch.zeros_like(mask, dtype=torch.uint8)
        alpha[mask] = 105
        rgba = torch.zeros((*mask.shape, 4), dtype=torch.uint8)
        rgba[..., 0] = color[0]
        rgba[..., 1] = color[1]
        rgba[..., 2] = color[2]
        rgba[..., 3] = alpha
        layer = Image.fromarray(rgba.numpy(), mode="RGBA")
        base = Image.alpha_composite(base, layer)
        draw = ImageDraw.Draw(base)
        box = prediction["boxes"][index].tolist()
        label_id = int(prediction["labels"][index])
        label = categories[label_id]
        score = float(prediction["scores"][index])
        draw.rectangle(box, outline=(*color, 255), width=3)
        draw.text((box[0] + 3, box[1] + 3), f"{label} {score:.3f}", fill=(*color, 255))
    return base.convert("RGB"), selected.numel()


def execute(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("이 데모는 지시대로 GPU를 사용해야 하지만 CUDA를 사용할 수 없습니다.")
    device = torch.device("cuda")
    image_path = resolve_image(args.image)
    image = Image.open(image_path).convert("RGB")
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(weights=weights).to(device).eval()
    tensor = pil_to_tensor(image).float().div(255).to(device)
    with torch.inference_mode():
        raw = model([tensor])[0]
    prediction = {name: value.detach().cpu() for name, value in raw.items()}
    categories = list(weights.meta["categories"])
    keep = (prediction["scores"] >= args.score_threshold).nonzero().flatten()
    print(f"device={device}, image={image_path}")
    print(f"score_threshold={args.score_threshold:.2f}, detections={keep.numel()}")
    for rank, index in enumerate(keep.tolist(), start=1):
        label = categories[int(prediction["labels"][index])]
        score = float(prediction["scores"][index])
        box = [round(float(value), 2) for value in prediction["boxes"][index]]
        print(f"검출 {rank}: class={label}, score={score:.4f}, box={box}")

    rendered, count = overlay_predictions(
        image, prediction, categories, args.score_threshold
    )
    output_path = Path(__file__).resolve().parent.parent / "logs" / "maskrcnn_overlay.png"
    rendered.save(output_path)
    print(f"overlay={output_path}, masks={count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="난수 시드")
    parser.add_argument("--image", type=str, default=None, help="입력 이미지 경로")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(run_logged(__file__, arguments.seed, lambda: execute(arguments)))
