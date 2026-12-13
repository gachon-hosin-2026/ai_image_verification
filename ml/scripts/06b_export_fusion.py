# 6단계 (여러 백본) — CLIP + DINOv2 처럼 백본이 둘 이상인 앙상블을 서비스용 ONNX 하나로 (exp017)
# 06_export_onnx.py 와 같은 입력·출력 형식 → backend 코드는 그대로, detector.onnx 만 바꾸면 됨
#   입력 input (N, 3, 224, 224): ImageNet 평균/표준편차로 정규화된 값 (backend stage3 그대로)
#   출력 p_real (N, 1): 모든 판단층 실사 확률(sigmoid)의 단순 평균
#        patch_map (N, 16, 16): 모든 판단층을 조각별 특징에 적용한 실사 확률의 평균 (히트맵)
# 1. members: 백본 설정 하나 + 그 백본의 특징을 쓰는 판단층들
#    CLIP 중간층 백본이면 마지막 층 판단층(768차원)은 특징의 끝부분에 적용 (06_export_onnx.py 와 같은 규칙)
# 2. DINOv2 (timm ViT): 전체 특징 = CLS 토큰, 조각별 특징 = 나머지 토큰 (forward_features 의 norm 뒤)
# 3. 판단층은 로지스틱 회귀(head.joblib, 선형층으로 합침) 또는 MLP(mlp.pt, exp018) — 폴더에 있는 것을 씀
# 4. threshold (기본 0.5): 검증 세트로 고른 기준값 t 를 서버 파일 안에서 0.5 로 옮김 (exp018)
#    p' = sigmoid(logit(p) − logit(t)) → backend 는 그대로 0.5·점수 구간을 씀 (순서는 그대로, AUC 같음)
# 5. 내보낸 뒤 확인 (하나라도 다르면 멈춤)
#    ① 조각 경로의 전체 특징 = 원래 백본 출력  ② PyTorch = ONNX  ③ 합친 선형층 = sklearn 판단층(predict_proba) 평균
#
# 설정 예 (configs/exp017_fusion.yaml):
#   name: exp017_fusion
#   image_size: 224
#   members:
#     - config: configs/exp012_jpeghist_mid.yaml        # CLIP ViT-L/14 + 중간층 8·12·16·20
#       heads: [exp011_jpeghist, exp014_openfake_mid]
#     - config: configs/exp017_dino_full.yaml           # DINOv2 ViT-B/14
#       heads: [exp017_dino_full]
# 사용: python scripts/06b_export_fusion.py --config configs/exp017_fusion.yaml
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backbones import IMAGENET_MEAN, IMAGENET_STD, build_backbone  # noqa: E402
from common import LABEL_REAL, ML_DIR, artifacts_dir, load_config, rel, set_seed  # noqa: E402
import mlp_head  # noqa: E402

_spec = importlib.util.spec_from_file_location("export06", Path(__file__).with_name("06_export_onnx.py"))
export06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export06)


# 백본 → (전체 특징, 조각별 특징 (N, h, w, 차원))
def features(backbone, x):
    if getattr(backbone, "clip", None) is not None:  # CLIP (open_clip): 06 과 같은 경로
        return export06._patch_features(backbone, x)
    if hasattr(backbone, "patch_embed") and hasattr(backbone, "num_prefix_tokens"):  # timm ViT (DINOv2)
        f = backbone.forward_features(x)
        pooled = backbone.forward_head(f, pre_logits=True)
        tok = f[:, backbone.num_prefix_tokens:]
        gh, gw = backbone.patch_embed.grid_size
        return pooled, tok.reshape(-1, gh, gw, tok.shape[-1])
    return export06._patch_features(backbone, x)


# 백본 1개 + 그 백본의 판단층들 (선형 판단층은 한 행렬로 묶고, MLP 는 따로 계산)
class Member(torch.nn.Module):
    # weight·bias: 선형 판단층들, mlps: MLP 판단층들, mean·std: 백본 입력 정규화 값
    def __init__(self, backbone, mean, std, weight: np.ndarray, bias: np.ndarray, mlps: list | None = None):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("bb_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("bb_std", torch.tensor(std).view(1, 3, 1, 1))
        self.head = None
        if len(weight):
            self.head = torch.nn.Linear(weight.shape[1], weight.shape[0])
            with torch.no_grad():
                self.head.weight.copy_(torch.from_numpy(weight).float())
                self.head.bias.copy_(torch.from_numpy(bias).float())
        self.mlps = torch.nn.ModuleList(mlps or [])

    # 특징 → 판단층마다 실사 logit
    def _logits(self, f):
        outs = ([self.head(f)] if self.head is not None else []) + [m(f) for m in self.mlps]
        return torch.cat(outs, -1)

    # 0~1 이미지 → (조각별 지도 포함) 판단층마다 실사 확률
    def forward(self, x01):
        pooled, patches = features(self.backbone, (x01 - self.bb_mean) / self.bb_std)
        return self._logits(pooled), (None if patches is None else self._logits(patches))


# 여러 백본 묶음의 평균 + 기준값 보정 → backend 가 쓰는 p_real·patch_map 출력
class FusionDetector(torch.nn.Module):
    # threshold: 검증 세트로 고른 기준값 (파일 안에서 0.5 로 옮김)
    def __init__(self, members: list[Member], threshold: float = 0.5):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        self.shift = float(np.log(threshold / (1 - threshold)))  # logit(t): 기준값 t 를 0.5 로 옮기는 값
        self.register_buffer("in_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    # ImageNet 정규화된 입력 → p_real (N,1), patch_map (N,16,16)
    def forward(self, x):
        x01 = x * self.in_std + self.in_mean  # backend 입력을 0~1 로 되돌림
        outs = [m(x01) for m in self.members]
        p_real = self._cal(torch.sigmoid(torch.cat([o[0] for o in outs], -1)).mean(-1, keepdim=True))
        if any(o[1] is None for o in outs):
            return p_real
        maps = [torch.sigmoid(o[1]).permute(0, 3, 1, 2) for o in outs]  # (N, 판단층 수, h, w)
        h, w = max(m.shape[-2] for m in maps), max(m.shape[-1] for m in maps)
        maps = [m if m.shape[-2:] == (h, w) else torch.nn.functional.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
                for m in maps]  # 격자가 다르면 큰 쪽에 맞춤 (CLIP ViT-L/14 · DINOv2 B/14 는 둘 다 16×16 이라 그대로)
        return p_real, self._cal(torch.cat(maps, 1).mean(1))

    # p' = sigmoid(logit(p) − logit(t)) → t 가 0.5 로 옮겨짐
    def _cal(self, p):
        if self.shift == 0.0:
            return p
        p = p.clamp(1e-6, 1 - 1e-6)
        return torch.sigmoid(torch.log(p) - torch.log1p(-p) - self.shift)


# 설정 읽기 → 모델 묶기 → PyTorch·ONNX 결과 비교 → detector.onnx 저장
def main() -> None:
    ap = argparse.ArgumentParser(description="여러 백본 앙상블 → detector.onnx")
    ap.add_argument("--config", required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    size = cfg.get("image_size", 224)
    members, checks, names = [], [], []
    for m in cfg["members"]:
        mcfg = load_config(m["config"])
        backbone, dim, mean, std = build_backbone(mcfg)
        lin = [h for h in m["heads"] if not (ML_DIR / "artifacts" / h / "mlp.pt").exists()]
        mlp_names = [h for h in m["heads"] if (ML_DIR / "artifacts" / h / "mlp.pt").exists()]
        pipes = [joblib.load(ML_DIR / "artifacts" / h / "head.joblib")["pipeline"] for h in lin]
        mlps = [mlp_head.load(ML_DIR / "artifacts" / h / "mlp.pt") for h in mlp_names]
        weight = np.zeros((len(pipes), dim), dtype=np.float32)
        bias = np.zeros(len(pipes), dtype=np.float32)
        for i, p in enumerate(pipes):
            w, b = export06.fold_head(p)
            if len(w) > dim:
                sys.exit(f"판단층 {lin[i]} 차원({len(w)})이 백본 {m['config']} 특징({dim})보다 큽니다.")
            weight[i, dim - len(w):] = w  # 짧은 판단층은 특징의 끝부분 (CLIP 마지막 층)
            bias[i] = b
        for h, mm in zip(mlp_names, mlps):
            if mm.dim > dim:
                sys.exit(f"MLP {h} 차원({mm.dim})이 백본 {m['config']} 특징({dim})보다 큽니다.")
        members.append(Member(backbone, mean, std, weight, bias, mlps))
        checks.append((pipes, mlps, dim))
        names += lin + mlp_names
    threshold = float(cfg.get("threshold", 0.5))
    model = FusionDetector(members, threshold).eval()

    dummy = torch.randn(2, 3, size, size)
    with torch.no_grad():
        x01 = dummy * model.in_std + model.in_mean
        p_ref, sk = [], []
        for mem, (pipes, mlps, dim) in zip(model.members, checks):
            xb = (x01 - mem.bb_mean) / mem.bb_std
            pooled, _ = features(mem.backbone, xb)
            full = mem.backbone(xb)
            gap = float((pooled - full).abs().max())
            if gap > 1e-4:  # ①
                sys.exit(f"조각 경로의 전체 특징이 원래 백본 출력과 다릅니다 (최대 {gap:.5f}).")
            f = full.numpy()
            for p in pipes:  # ③ sklearn 판단층으로 직접 계산한 실사 확률
                sk.append(p.predict_proba(f[:, -p.n_features_in_:])[:, list(p.classes_).index(LABEL_REAL)])
            for mm in mlps:  # MLP 는 따로 계산 (mlp_head.predict)
                sk.append(mlp_head.predict(mm, f.astype(np.float32)))
        ref = model(dummy)
    ref = [r.numpy() for r in (ref if isinstance(ref, tuple) else (ref,))]
    sk_mean = np.mean(sk, axis=0)
    if threshold != 0.5:
        q = np.clip(sk_mean, 1e-6, 1 - 1e-6)
        sk_mean = 1 / (1 + np.exp(-(np.log(q / (1 - q)) - np.log(threshold / (1 - threshold)))))
    gap3 = float(np.abs(ref[0][:, 0] - sk_mean).max())
    if gap3 > 1e-3:
        sys.exit(f"합친 선형층과 sklearn 판단층 결과가 다릅니다 (최대 {gap3:.5f}).")

    out = artifacts_dir(cfg)
    onnx_path = out / "detector.onnx"
    outputs = ["p_real"] if len(ref) == 1 else ["p_real", "patch_map"]
    torch.onnx.export(model, (dummy,), str(onnx_path), input_names=["input"], output_names=outputs,
                      dynamic_axes={"input": {0: "batch"}, **{n: {0: "batch"} for n in outputs}},
                      opset_version=args.opset, dynamo=False)

    import onnxruntime as ort  # ②

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": dummy.numpy()})
    diff = max(float(np.abs(r - g).max()) for r, g in zip(ref, got))
    if diff > 1e-3:
        sys.exit(f"PyTorch 와 ONNX 결과 차이가 큽니다 (최대 {diff:.5f}).")
    mb = onnx_path.stat().st_size / 1e6
    heat = f"patch_map(N,{ref[1].shape[1]},{ref[1].shape[2]})" if len(ref) > 1 else "없음"
    print(f"{rel(onnx_path)} ({mb:.1f} MB) · 백본 {len(members)}개 · 판단층 {len(names)}개 평균 ({', '.join(names)})"
          f" · 기준값 {threshold:g} · 출력 p_real(N,1) · 히트맵 {heat} · ONNX 오차 {diff:.2e} · sklearn 오차 {gap3:.2e}")
    if mb > 2000:
        print("   2GB 를 넘어 가중치가 별도 파일로 나뉘었을 수 있어요 (같은 폴더의 파일을 함께 복사)")
    print("   backend/models/detector.onnx 로 복사해서 사용하세요. (Git 에는 올리지 않음)")


if __name__ == "__main__":
    main()
