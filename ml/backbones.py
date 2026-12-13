# 사전학습 백본 불러오기 + 입력 전처리
# 1. timm(ConvNeXt, ViT 등)과 open_clip(CLIP) 백본을 같은 방식으로 다룸 → (모델, 피처 차원, 평균, 표준편차)
# 2. 백본은 분류 헤드를 떼고 피처만 내도록 불러옴. 학습은 하지 않음(동결)
# 3. 전처리는 backend(stage0)와 같은 방식(input_mode: resize)을 기본으로 함
from __future__ import annotations

import hashlib
from pathlib import Path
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
        # timm_kwargs: 모델 만들 때 넘길 값 (예: DINOv2 는 img_size: 224 → 위치 임베딩을 224 에 맞춤)
        model = timm.create_model(name, pretrained=cfg.get("pretrained_weights", True), num_classes=0,
                                  **(cfg.get("timm_kwargs") or {}))
        dc = timm.data.resolve_data_config({}, model=model)
        mean, std, dim = tuple(dc["mean"]), tuple(dc["std"]), model.num_features

    elif lib == "open_clip":
        import open_clip

        clip, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=cfg.get("pretrained", "openai"))
        layers = list(cfg.get("clip_layers") or [])
        model = _ClipImageEncoder(clip, layers)
        norm = preprocess.transforms[-1]
        mean, std = tuple(norm.mean), tuple(norm.std)
        dim = clip.visual.output_dim + len(layers) * clip.visual.transformer.width

    else:
        raise ValueError(f"모르는 backbone_lib: {lib} (timm / open_clip)")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)  # 동결
    return model, dim, mean, std


# CLIP 이미지 인코더 (layers 를 주면 중간층 특징도 이어 붙임)
class _ClipImageEncoder(torch.nn.Module):
    # CLIP 모델과 같이 쓸 중간층 번호
    def __init__(self, clip, layers: list[int] | None = None):
        super().__init__()
        self.clip = clip
        self.layers = list(layers or [])

    # 이미지 → 특징 (중간층이 없으면 CLIP 기본 출력)
    def forward(self, x):
        if not self.layers:
            return self.clip.encode_image(x)
        return clip_multilayer(self.clip.visual, x, self.layers)[0]


# CLIP 중간층 특징 (exp010)
# 1. 마지막 층 특징은 "무엇이 찍혔나" 같은 의미 정보 위주 → AI 흔적 같은 질감 정보는 중간 층에 더 많이 남아 있음
# 2. 지정한 층(1부터 셈, ViT-L 은 24층)의 클래스 토큰을 꺼내 마지막 특징(proj 후 768차원) 뒤에 이어 붙임
#    예: clip_layers [8, 12, 16, 20] → 4 × 1024 + 768 = 4864 차원
# 3. with_patches=True 면 같은 방식으로 조각(패치)별 특징도 만듦 → 06 의 히트맵(patch_map)용
def clip_multilayer(v, x, layers: list[int], with_patches: bool = False):
    t = v._embeds(x)
    cls, toks = [], []
    for i, block in enumerate(v.transformer.resblocks, 1):
        t = block(t)
        if i in layers:
            cls.append(t[:, 0])
            if with_patches:
                toks.append(t[:, 1:])
    pooled, tokens = v._pool(t)
    if v.proj is not None:
        pooled, tokens = pooled @ v.proj, tokens @ v.proj
    feat = torch.cat(cls + [pooled], dim=-1)
    patches = torch.cat(toks + [tokens], dim=-1) if with_patches else None
    return feat, patches


# 이미지 → (3, size, size) 0~1 텐서
# 1. resize: 이미지 전체를 size×size 로 리사이즈 (backend stage0 와 동일, BICUBIC)
# 2. center_crop: 리사이즈 없이 가운데 size×size 를 잘라냄 (생성 흔적 보존 실험용)
# 3. crop5: region×region 영역(기본 448)의 조각 5개(네 귀퉁이 + 가운데) 중 하나 (exp006, 사진을 덜 줄이는 방식)
#    - 어느 조각인지는 파일 경로로 정해서 다시 실행해도 같음 → 학습 때 다섯 위치를 고르게 봄
#    - 서버·평가에서는 다섯 조각을 모두 보고 실사 확률을 평균냄 (five_crops)
def load_image(path, size: int = 224, mode: str = "resize", region: int = 448) -> torch.Tensor:
    with Image.open(path) as im:
        img = im.convert("RGB")
    if mode == "crop5":
        k = int(hashlib.sha256("/".join(Path(path).parts[-3:]).encode()).hexdigest()[:8], 16) % 5
        return _to_tensor(five_crops(img, region, size)[k])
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
        raise ValueError(f"모르는 input_mode: {mode} (resize / center_crop / crop5)")
    return _to_tensor(img)


# PIL 이미지 → 0~1 텐서 (C, H, W)
def _to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


# 사진 → 224 조각 5개 (exp006)
# 1. resize_short 가 있으면 짧은 변을 그 값으로 줄임 (서버: 480 = 학습 범위 448~512 의 가운데, LANCZOS)
# 2. 그래도 짧은 변이 region 보다 작으면 region 으로 확대 (BICUBIC, 저해상도 사진)
# 3. 가운데 region×region 을 자르고, 네 귀퉁이 + 가운데에서 size×size 조각 5개
#    (region 448, size 224 면 네 귀퉁이가 영역을 빈틈없이 덮음)
# 학습(04)은 resize_short 없이 부름: 02 에서 이미 448 로 잘라 둔 이미지라 그대로 자르기만 함
def five_crops(img: Image.Image, region: int = 448, size: int = 224, resize_short: int | None = None) -> list[Image.Image]:
    img = img.convert("RGB")
    w, h = img.size
    if resize_short and min(w, h) > resize_short:
        s = resize_short / min(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
        w, h = img.size
    if min(w, h) < region:
        s = region / min(w, h)
        img = img.resize((max(region, round(w * s)), max(region, round(h * s))), Image.Resampling.BICUBIC)
        w, h = img.size
    l, t = (w - region) // 2, (h - region) // 2
    img = img.crop((l, t, l + region, t + region))
    m, e = (region - size) // 2, region - size
    return [img.crop((x, y, x + size, y + size)) for x, y in ((0, 0), (e, 0), (0, e), (e, e), (m, m))]


# 채널별 평균·표준편차로 정규화
def normalize(x: torch.Tensor, mean: tuple, std: tuple) -> torch.Tensor:
    m = torch.tensor(mean, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s
