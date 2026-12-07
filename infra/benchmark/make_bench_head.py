# 측정용 임시 헤드 만들기 — 학습한 헤드가 없는 백본도 ONNX 로 내보내 속도·메모리를 재기 위함
# 1. 백본 출력 차원에 맞는 StandardScaler + LogisticRegression 을 무작위 피처로 학습 → head.joblib
# 2. ml/artifacts/<설정 name>/head.joblib 에 저장 → ml/scripts/06_export_onnx.py 가 그대로 사용
# 3. 이미 진짜 헤드가 있으면 덮어쓰지 않음 (실험 결과 보호)
# 4. 이 헤드로 만든 모델의 점수는 의미 없음. 서비스에 쓰지 말 것
#
# 사용 예 (ml/ 폴더에서, ml/.venv 로):
#   python ../infra/benchmark/make_bench_head.py --config ../infra/benchmark/configs/clip_vitl14.yaml
#   python scripts/06_export_onnx.py --config ../infra/benchmark/configs/clip_vitl14.yaml
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ML_DIR = Path(__file__).resolve().parents[2] / "ml"
sys.path.insert(0, str(ML_DIR))
from common import artifacts_dir, load_config, rel  # noqa: E402

# 백본별 출력 차원 (가중치를 내려받지 않고 알 수 있게 미리 적어 둠)
KNOWN_DIMS = {("open_clip", "ViT-L-14"): 768, ("open_clip", "ViT-B-16"): 512, ("timm", "convnext_tiny"): 768}


# 측정용 임시 헤드(head.joblib) 저장 → 06_export_onnx.py 가 그대로 사용 (진짜 헤드가 있으면 덮어쓰지 않음)
def main() -> None:
    ap = argparse.ArgumentParser(description="측정용 임시 헤드 → head.joblib")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(Path(args.config).resolve())
    out = artifacts_dir(cfg) / "head.joblib"
    if out.exists():
        print(f"이미 있음 → 그대로 사용: {rel(out)}")
        return

    key = (cfg.get("backbone_lib", "timm"), cfg["backbone"])
    dim = KNOWN_DIMS.get(key)
    if dim is None:
        sys.exit(f"{key} 의 출력 차원을 모릅니다. KNOWN_DIMS 에 추가하세요.")

    rng = np.random.default_rng(cfg.get("seed", 42))
    x = rng.standard_normal((200, dim)).astype(np.float32)
    y = np.repeat([0, 1], 100)  # 0 = AI, 1 = 실사 (06 이 클래스 순서를 확인함)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)).fit(x, y)
    joblib.dump({"pipeline": pipe, "bench_dummy": True}, out)
    print(f"✅ 측정용 임시 헤드 저장: {rel(out)} (차원 {dim}) · 점수는 의미 없음")


if __name__ == "__main__":
    main()
