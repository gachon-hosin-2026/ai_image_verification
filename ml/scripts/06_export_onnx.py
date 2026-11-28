# 6단계 — 서비스용 ONNX 모델 내보내기 (백본 + 학습한 헤드를 한 파일로)
# 1. backend 가 넣어 주는 입력 그대로 받도록 만듦: (N, 3, 224, 224), ImageNet 평균/표준편차로 정규화된 값
#    백본이 다른 정규화(CLIP 등)를 쓰면 모델 안에서 바꿔 줌. 그래서 backend 전처리는 안 바꿔도 됨
# 2. 출력은 p_real (N, 1): 실사일 확률 0~1 → backend stage3 의 dl_human_prob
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
from backbones import IMAGENET_MEAN, IMAGENET_STD, build_backbone  # noqa: E402
from common import LABEL_REAL, artifacts_dir, load_config, rel, set_seed  # noqa: E402


class Detector(torch.nn.Module):
    def __init__(self, backbone, mean, std, weight: np.ndarray, bias: float):
        super().__init__()
        self.backbone = backbone
        # ImageNet 정규화 → 0~1 → 백본 정규화 로 바꾸는 값
        self.register_buffer("in_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.register_buffer("bb_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("bb_std", torch.tensor(std).view(1, 3, 1, 1))
        self.head = torch.nn.Linear(weight.shape[0], 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(weight).float().view(1, -1))
            self.head.bias.fill_(float(bias))

    def forward(self, x):
        x = x * self.in_std + self.in_mean          # backend 입력을 0~1 로 되돌림
        x = (x - self.bb_mean) / self.bb_std        # 백본이 기대하는 정규화
        f = self.backbone(x)
        return torch.sigmoid(self.head(f))          # p_real


# StandardScaler + LogisticRegression 을 선형층 하나로 합침
# w·((x-μ)/σ) + b  =  (w/σ)·x + (b - Σ wμ/σ)
def fold_head(pipeline) -> tuple[np.ndarray, float]:
    scaler, lr = pipeline.named_steps["standardscaler"], pipeline.named_steps["logisticregression"]
    if list(lr.classes_) != sorted(lr.classes_) or lr.classes_[1] != LABEL_REAL:
        raise ValueError("클래스 순서가 예상과 다릅니다 (1 = 실사 여야 함)")
    w = lr.coef_[0] / scaler.scale_
    b = lr.intercept_[0] - float(np.sum(lr.coef_[0] * scaler.mean_ / scaler.scale_))
    return w.astype(np.float32), b


def main() -> None:
    ap = argparse.ArgumentParser(description="백본+헤드 → detector.onnx")
    ap.add_argument("--config", required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))  # 04 단계와 같은 시드 (가중치 없이 테스트할 때도 같은 백본이 되도록)
    out = artifacts_dir(cfg)
    head_path = out / "head.joblib"
    if not head_path.exists():
        sys.exit(f"{rel(head_path)} 가 없습니다. 05_train_head.py 를 먼저 실행하세요.")

    saved = joblib.load(head_path)
    weight, bias = fold_head(saved["pipeline"])
    backbone, dim, mean, std = build_backbone(cfg)
    model = Detector(backbone, mean, std, weight, bias).eval()

    size = cfg.get("image_size", 224)
    dummy = torch.randn(2, 3, size, size)
    onnx_path = out / "detector.onnx"
    torch.onnx.export(
        model, (dummy,), str(onnx_path),
        input_names=["input"], output_names=["p_real"],
        dynamic_axes={"input": {0: "batch"}, "p_real": {0: "batch"}},
        opset_version=args.opset,
        dynamo=False,
    )

    # 확인: PyTorch 와 ONNX 결과 비교
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(dummy).numpy()
    got = sess.run(None, {"input": dummy.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    if diff > 1e-3:
        sys.exit(f"⚠️ PyTorch 와 ONNX 결과 차이가 큽니다 (최대 {diff:.5f}). 내보내기를 확인하세요.")

    mb = onnx_path.stat().st_size / 1e6
    print(f"✅ {rel(onnx_path)} ({mb:.1f} MB) · 입력 input(N,3,{size},{size}) → 출력 p_real(N,1) · 오차 {diff:.2e}")
    print("   backend/models/detector.onnx 로 복사해서 사용하세요. (Git 에는 올리지 않음)")


if __name__ == "__main__":
    main()
