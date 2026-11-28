# 사전학습 백본 불러오기 + 입력 전처리
# 1. timm(ConvNeXt, ViT 등)과 open_clip(CLIP) 백본을 같은 방식으로 다룸 → (모델, 피처 차원, 평균, 표준편차)
# 2. 백본은 분류 헤드를 떼고 피처만 내도록 불러옴. 학습은 하지 않음(동결)
# 3. 전처리는 backend(stage0)와 같은 방식(input_mode: resize)을 기본으로 함
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# 백본 만들기
# 반환: (피처만 내는 모델, 피처 차원, 모델이 기대하는 mean, std)
def build_backbone(cfg: dict[str, Any]) -> tuple[torch.nn.Module, int, tuple, tuple]:
    lib = cfg.get("backbone_lib", "timm")
    name = cfg["backbone"]

    if lib == "timm":
        import timm

        # num_classes=0 → 헤드 제거 / pretrained_weights: false 는 동작 확인용(가중치 다운로드 없이)
        model = timm.create_model(name, pretrained=cfg.get("pretrained_weights", True), num_classes=0)
        dc = timm.data.resolve_data_config({}, model=model)
        mean, std, dim = tuple(dc["mean"]), tuple(dc["std"]), model.num_features

    elif lib == "open_clip":
        import open_clip

        clip, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=cfg.get("pretrained", "openai"))
        model = _ClipImageEncoder(clip)
        norm = preprocess.transforms[-1]
        mean, std = tuple(norm.mean), tuple(norm.std)
        dim = clip.visual.output_dim

    else:
        raise ValueError(f"모르는 backbone_lib: {lib} (timm / open_clip)")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)  # 동결
    return model, dim, mean, std


class _ClipImageEncoder(torch.nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.clip = clip

    def forward(self, x):
        return self.clip.encode_image(x)


# 이미지 → (3, size, size) 0~1 텐서
# 1. resize: 이미지 전체를 size×size 로 리사이즈 (backend stage0 와 동일, BICUBIC)
# 2. center_crop: 리사이즈 없이 가운데 size×size 를 잘라냄 (생성 흔적 보존 실험용)
def load_image(path, size: int = 224, mode: str = "resize") -> torch.Tensor:
    with Image.open(path) as im:
        img = im.convert("RGB")
    if mode == "resize":
        img = img.resize((size, size), Image.Resampling.BICUBIC)
    elif mode == "center_crop":
        w, h = img.size
        if min(w, h) < size:  # 너무 작으면 어쩔 수 없이 확대
            s = size / min(w, h)
            img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.Resampling.BICUBIC)
            w, h = img.size
        left, top = (w - size) // 2, (h - size) // 2
        img = img.crop((left, top, left + size, top + size))
    else:
        raise ValueError(f"모르는 input_mode: {mode} (resize / center_crop)")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def normalize(x: torch.Tensor, mean: tuple, std: tuple) -> torch.Tensor:
    m = torch.tensor(mean, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s
