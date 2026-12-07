# 6단계 — 서비스용 ONNX 모델 내보내기 (백본 + 학습한 헤드를 한 파일로)
# 1. backend 가 넣어 주는 입력 그대로 받도록 만듦: (N, 3, 224, 224), ImageNet 평균/표준편차로 정규화된 값
#    백본이 다른 정규화(CLIP 등)를 쓰면 모델 안에서 바꿔 줌. 그래서 backend 전처리는 안 바꿔도 됨
# 2. 출력은 p_real (N, 1): 실사일 확률 0~1 → backend stage3 의 dl_human_prob
#    + patch_map (N, h, w): 조각(패치)별 실사 확률 → backend stage3 히트맵 (지원하는 백본만, 아래 _patch_features 참고)
#    ONNX Runtime 은 역전파(gradient)를 못 하므로, 헤드(선형층)를 조각별 특징에 그대로 적용해서 한 번의 계산으로 히트맵을 만듦
# 3. 내보낸 뒤 같은 이미지로 PyTorch 결과와 ONNX 결과가 같은지 자동 확인
# 4. 결과 파일 artifacts/<실험이름>/detector.onnx 를 backend/models/ 에 복사해서 사용
#
# 사용 예:
#   python scripts/06_export_onnx.py --config configs/exp000_baseline.yaml
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backbones import IMAGENET_MEAN, IMAGENET_STD, build_backbone, clip_multilayer  # noqa: E402
from common import LABEL_REAL, artifacts_dir, load_config, rel, set_seed  # noqa: E402


# 판단층이 여러 개면(앙상블, exp013) 각 실사 확률의 평균을 냄
# weight: (판단층 수, 특징 차원), bias: (판단층 수,)  — 판단층 1개면 예전과 똑같음
class Detector(torch.nn.Module):
    # 백본 + 정규화 값 + 판단층 가중치
    def __init__(self, backbone, mean, std, weight: np.ndarray, bias):
        super().__init__()
        self.backbone = backbone
        # ImageNet 정규화 → 0~1 → 백본 정규화 로 바꾸는 값
        self.register_buffer("in_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.register_buffer("bb_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("bb_std", torch.tensor(std).view(1, 3, 1, 1))
        weight = np.atleast_2d(weight)
        self.head = torch.nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(weight).float())
            self.head.bias.copy_(torch.tensor(np.atleast_1d(bias), dtype=torch.float32))

    # 이미지 → (실사 확률, 조각별 실사 확률 지도)
    def forward(self, x):
        x = x * self.in_std + self.in_mean          # backend 입력을 0~1 로 되돌림
        x = (x - self.bb_mean) / self.bb_std        # 백본이 기대하는 정규화
        pooled, patches = _patch_features(self.backbone, x)
        p_real = torch.sigmoid(self.head(pooled)).mean(-1, keepdim=True)
        if patches is None:
            return p_real
        return p_real, torch.sigmoid(self.head(patches)).mean(-1)  # patch_map (N, h, w)


# 백본 출력(전체 특징) + 조각별 특징 (N, h, w, 차원)
# 1. CLIP ViT (open_clip, 클래스 토큰 방식): 마지막 층의 패치 토큰을 전체 특징과 같은 공간(proj)으로 보냄
#    (clip_layers 가 있으면 그 층들의 패치 토큰도 이어 붙임 → backbones.clip_multilayer)
# 2. timm CNN (ConvNeXt 등): 마지막 특징 지도의 각 위치를 1×1 이미지처럼 헤드 앞단(pool·norm)에 통과시킴
# 3. 그 밖의 백본은 조각별 특징 없음 (None) → p_real 만 내보내고, backend 는 히트맵 없이 동작
# 4. 전체 특징은 원래 백본 출력과 같은 값이어야 함 → main() 에서 자동 확인
def _patch_features(backbone, x):
    clip = getattr(backbone, "clip", None)
    if clip is not None:
        v = clip.visual
        if getattr(v, "attn_pool", None) is None and getattr(v, "pool_type", "") == "tok" and v.proj is not None:
            if getattr(backbone, "layers", None):  # 중간층 특징을 같이 쓰는 경우 (exp010): 조각별 특징도 같은 층들을 이어 붙임
                pooled, tokens = clip_multilayer(v, x, backbone.layers, with_patches=True)
                gh, gw = v.grid_size
                return pooled, tokens.reshape(-1, gh, gw, tokens.shape[-1])
            t = v.transformer(v._embeds(x))
            pooled, tokens = v._pool(t)
            pooled, tokens = pooled @ v.proj, tokens @ v.proj
            gh, gw = v.grid_size  # 패치 격자 크기 (ViT-L/14, 224 입력 → 16×16)
            return pooled, tokens.reshape(-1, gh, gw, tokens.shape[-1])
        return backbone(x), None
    if hasattr(backbone, "forward_features") and hasattr(backbone, "forward_head"):
        f = backbone.forward_features(x)
        if f.dim() == 4:
            n, c, h, w = f.shape
            pooled = backbone.forward_head(f, pre_logits=True)
            cells = f.permute(0, 2, 3, 1).reshape(n * h * w, c, 1, 1)
            patches = backbone.forward_head(cells, pre_logits=True).reshape(n, h, w, -1)
            return pooled, patches
    return backbone(x), None


# StandardScaler + LogisticRegression 을 선형층 하나로 합침
# w·((x-μ)/σ) + b  =  (w/σ)·x + (b - Σ wμ/σ)
def fold_head(pipeline) -> tuple[np.ndarray, float]:
    scaler, lr = pipeline.named_steps["standardscaler"], pipeline.named_steps["logisticregression"]
    if list(lr.classes_) != sorted(lr.classes_) or lr.classes_[1] != LABEL_REAL:
        raise ValueError("클래스 순서가 예상과 다릅니다 (1 = 실사 여야 함)")
    w = lr.coef_[0] / scaler.scale_
    b = lr.intercept_[0] - float(np.sum(lr.coef_[0] * scaler.mean_ / scaler.scale_))
    return w.astype(np.float32), b


# 백본 + 학습한 헤드를 ONNX 한 파일로 내보내기 → PyTorch 결과와 같은지 확인
def main() -> None:
    ap = argparse.ArgumentParser(description="백본+헤드 → detector.onnx")
    ap.add_argument("--config", required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))  # 04 단계와 같은 시드 (가중치 없이 테스트할 때도 같은 백본이 되도록)
    out = artifacts_dir(cfg)
    head_path = out / "head.joblib"
    if not cfg.get("ensemble_heads") and not head_path.exists():
        sys.exit(f"{rel(head_path)} 가 없습니다. 05_train_head.py 를 먼저 실행하세요.")
    out.mkdir(parents=True, exist_ok=True)

    backbone, dim, mean, std = build_backbone(cfg)
    # ensemble_heads: 여러 실험의 판단층을 한 파일로 (백본은 이 설정의 것 하나만 계산)
    # 특징 차원이 짧은 판단층(예: 마지막 층 768차원)은 특징의 끝부분에 적용 — clip_multilayer 가 마지막 특징을 맨 뒤에 붙이기 때문
    names = cfg.get("ensemble_heads") or []
    folds = [fold_head(joblib.load(out.parent / n / "head.joblib")["pipeline"]) for n in names] if names \
        else [fold_head(joblib.load(head_path)["pipeline"])]
    weight = np.zeros((len(folds), dim), dtype=np.float32)
    for i, (w, _) in enumerate(folds):
        if len(w) > dim:
            sys.exit(f"판단층 차원({len(w)})이 백본 특징({dim})보다 큽니다.")
        weight[i, dim - len(w):] = w
    model = Detector(backbone, mean, std, weight, np.array([b for _, b in folds], dtype=np.float32)).eval()

    size = cfg.get("image_size", 224)
    dummy = torch.randn(2, 3, size, size)

    # 조각별 특징으로 계산한 전체 특징이 원래 백본 출력과 같은지 확인 (다르면 p_real 이 학습 때와 달라짐)
    with torch.no_grad():
        xb = (dummy * model.in_std + model.in_mean - model.bb_mean) / model.bb_std
        pooled, patches = _patch_features(backbone, xb)
        gap = float((pooled - backbone(xb)).abs().max())
    if gap > 1e-4:
        sys.exit(f"⚠️ 조각별 특징 경로의 전체 특징이 원래 백본 출력과 다릅니다 (최대 {gap:.5f}).")

    outputs = ["p_real"] if patches is None else ["p_real", "patch_map"]
    axes = {"input": {0: "batch"}, **{name: {0: "batch"} for name in outputs}}
    onnx_path = out / "detector.onnx"
    torch.onnx.export(
        model, (dummy,), str(onnx_path),
        input_names=["input"], output_names=outputs,
        dynamic_axes=axes,
        opset_version=args.opset,
        dynamo=False,
    )

    # 확인: PyTorch 와 ONNX 결과 비교 (출력 전부)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(dummy)
    ref = [r.numpy() for r in (ref if isinstance(ref, tuple) else (ref,))]
    got = sess.run(None, {"input": dummy.numpy()})
    diff = max(float(np.abs(r - g).max()) for r, g in zip(ref, got))
    if diff > 1e-3:
        sys.exit(f"⚠️ PyTorch 와 ONNX 결과 차이가 큽니다 (최대 {diff:.5f}). 내보내기를 확인하세요.")

    mb = onnx_path.stat().st_size / 1e6
    heat = "없음 (이 백본은 미지원)" if patches is None else f"patch_map(N,{patches.shape[1]},{patches.shape[2]})"
    ens = f" · 판단층 {len(folds)}개 평균 ({', '.join(names)})" if names else ""
    print(f"✅ {rel(onnx_path)} ({mb:.1f} MB) · 입력 input(N,3,{size},{size}) → 출력 p_real(N,1) · 히트맵 {heat}{ens} · 오차 {diff:.2e}")
    print("   backend/models/detector.onnx 로 복사해서 사용하세요. (Git 에는 올리지 않음)")


if __name__ == "__main__":
    main()
