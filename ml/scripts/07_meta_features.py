# 7단계 — 메타 분류기(Stage 4) 학습용 피처 만들기
# 1. manifest 의 이미지마다 backend 의 Stage 0~3 코드를 그대로 불러서 Stage 4 입력 7개를 계산
#    (Stage 0 preprocess_bytes → Stage 1 메타데이터 → Stage 2 FFT·ELA → Stage 3 detector.onnx)
#    → 서버와 계산 방식이 어긋날 수 없음. 피처 이름·순서도 backend stage4_ensemble.FEATURE_ORDER 를 씀
# 2. 기본은 세트 B(메타 분류기 학습)·C(테스트)·D(처음 보는 생성기)만 계산. A 는 헤드 학습에 쓴 세트라 제외
# 3. 결과 CSV 에 한 줄씩 바로 추가 → 중간에 끊겨도 다시 실행하면 이어서 계산 (같은 path 는 건너뜀)
# 4. ⚠️ backend 패키지가 필요함: pip install -r ../backend/requirements.txt (ml/.venv 에 같이 설치)
# 5. ⚠️ detector.onnx 는 서비스에 넣을 모델과 같은 파일, manifest 는 그 모델을 학습한 것과 같은 base 에서 나온 것
#    (다른 데이터면 세트 B·C 가 헤드 학습 데이터와 겹칠 수 있음)
#
# 사용 예 (ml/ 폴더):
#   python scripts/07_meta_features.py --manifest data/manifests/augmented.csv \
#     --onnx artifacts/exp013_ensemble/detector.onnx --out artifacts/meta/exp013/features.csv
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ML_DIR.parent / "backend"
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from common import SPLIT_META, SPLIT_TEST, SPLIT_UNSEEN, read_manifest, resolve  # noqa: E402

try:
    from app.pipeline import stage1_metadata, stage2_forensics, stage3_model  # noqa: E402
    from app.pipeline.stage0_preprocess import preprocess_bytes  # noqa: E402
    from app.pipeline.stage4_ensemble import FEATURE_ORDER  # noqa: E402
except ImportError as e:
    sys.exit(f"backend 패키지를 불러오지 못함: {e}\n→ pip install -r ../backend/requirements.txt")

INFO_FIELDS = ["path", "label", "split", "variant", "generator", "source"]
FIELDS = INFO_FIELDS + list(FEATURE_ORDER)


# 이미지 1장 → Stage 4 입력 7개 (orchestrator._run_production 과 같은 순서·같은 함수)
def extract(raw: bytes, session, tmp: Path) -> dict[str, float]:
    pre = preprocess_bytes(raw)
    meta = stage1_metadata.analyze_metadata(pre.raw_bytes, pre.exif_bytes, pre.mime)
    forensics = stage2_forensics.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp / "ela.png")
    model = stage3_model.run_model(session, pre.model_tensor, pre.original_rgb, tmp / "gradcam.png")
    return {
        "dl_human_prob": model.dl_human_prob,
        "fft_hf_ratio": forensics.fft_hf_ratio,
        "fft_slope": forensics.fft_slope,
        "ela_mean": forensics.ela_mean,
        "ela_std": forensics.ela_std,
        "ela_top5_concentration": forensics.ela_top5_concentration,
        "meta_status_code": float(meta.status_code),
    }


# manifest 의 각 이미지에 서버 Stage 1~3 을 돌려 메타 분류기 피처 CSV 작성
def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4 메타 분류기용 피처 CSV 만들기 (backend 코드 사용)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--onnx", required=True, help="서비스에 넣을 detector.onnx")
    ap.add_argument("--out", required=True, help="결과 CSV (있으면 이어서 계산)")
    ap.add_argument("--splits", default=f"{SPLIT_META},{SPLIT_TEST},{SPLIT_UNSEEN}")
    ap.add_argument("--variants", default="", help="쉼표로 구분 (비우면 전부)")
    ap.add_argument("--limit", type=int, default=0, help="세트·변형마다 최대 장수 (0 = 전부, 연습용)")
    args = ap.parse_args()

    splits = set(args.splits.split(","))
    variants = set(filter(None, args.variants.split(",")))
    rows = [r for r in read_manifest(resolve(args.manifest))
            if r["split"] in splits and (not variants or r.get("variant", "orig") in variants)]
    if args.limit:
        seen: Counter = Counter()
        kept = []
        for r in rows:
            key = (r["split"], r.get("variant", "orig"), r["label"])
            if seen[key] < args.limit:
                seen[key] += 1
                kept.append(r)
        rows = kept

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            done = {r["path"] for r in csv.DictReader(f)}
    todo = [r for r in rows if r["path"] not in done]
    print(f"대상 {len(rows)}장 (이미 계산 {len(rows) - len(todo)}장) → {len(todo)}장 계산")

    session = stage3_model.load_model(resolve(args.onnx))
    failed: Counter = Counter()
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td, open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            w.writeheader()
        for i, r in enumerate(todo, 1):
            try:
                feats = extract(resolve(r["path"]).read_bytes(), session, Path(td))
            except Exception as e:  # 형식 오류·깨진 파일 등 → 서버도 400 으로 거절하는 이미지
                failed[type(e).__name__] += 1
                continue
            w.writerow({**{k: r.get(k, "") for k in INFO_FIELDS}, **feats})
            if i % 200 == 0 or i == len(todo):
                f.flush()
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(todo)}  ({rate:.1f}장/초, 남은 시간 약 {(len(todo) - i) / rate / 60:.0f}분)")

    if failed:
        print(f"실패(건너뜀): {dict(failed)}")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
