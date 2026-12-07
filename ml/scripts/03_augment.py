# 3단계 — 유통 경로 변형 만들기 (카톡·인스타·캡처·재압축·업스케일)
# 1. 정규화된 원본마다 실제 유통 경로를 흉내 낸 변형 이미지를 만들어 저장
# 2. 변형본은 원본의 group_id·split 을 그대로 물려받음. 그래서 같은 원본의 변형이 다른 세트로 새지 않음
# 3. 학습 때 변형을 넣을지(증강), 평가 때 경로별 정확도를 볼지는 실험 설정(yaml)에서 정함
#
# 사용 예:
#   python scripts/03_augment.py --manifest data/manifests/normalized.csv --out-dir data/processed/augmented
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_manifest, rel, resolve, write_manifest  # noqa: E402


# JPEG 으로 저장했다 다시 읽기 (압축 흔적 넣기)
def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# s 배로 크기 바꾸기
def scale(img: Image.Image, s: float, method=Image.BICUBIC) -> Image.Image:
    w, h = img.size
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), method)


# 변형 목록: 이름 → 함수
# 새 변형을 추가하면 여기 한 줄만 넣으면 됨 (이름은 results.csv 에 그대로 찍힘)
VARIANTS = {
    # 카카오톡 전송 흉내: 축소 + JPEG 75 (backend 재압축 테스트와 같은 값)
    "kakao": lambda im: jpeg(scale(im, 0.5, Image.LANCZOS), 75),
    # 강한 재압축
    "jpeg60": lambda im: jpeg(im, 60),
    # 여러 번 퍼나르기: JPEG 90 → 80 → 70
    "rejpeg3": lambda im: jpeg(jpeg(jpeg(im, 90), 80), 70),
    # 화면 캡처 흉내: 화면 배율로 확대 후 다시 줄임 (PNG 로 저장되므로 압축 없음)
    "capture": lambda im: scale(scale(im, 1.25, Image.BILINEAR), 0.8, Image.BILINEAR),
    # 일반 업스케일(보간 확대)
    "upscale2x": lambda im: scale(im, 2.0, Image.BICUBIC),
}


# 원본마다 유통 경로 변형 이미지 저장 → 새 manifest (group_id·split 은 원본 것 그대로)
def main() -> None:
    ap = argparse.ArgumentParser(description="유통 경로 변형 생성")
    ap.add_argument("--manifest", required=True, help="02_normalize 결과 (normalized.csv)")
    ap.add_argument("--out-dir", default="data/processed/augmented")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), help=f"만들 변형 (기본: 전부) {list(VARIANTS)}")
    ap.add_argument("--out-manifest", default=None, help="기본: 입력 manifest 옆 augmented.csv")
    args = ap.parse_args()

    unknown = set(args.variants) - set(VARIANTS)
    if unknown:
        sys.exit(f"모르는 변형: {unknown}")

    rows = read_manifest(resolve(args.manifest))
    out_dir = resolve(args.out_dir)
    out_rows = list(rows)  # 원본(orig) 줄은 그대로 포함

    for r in tqdm(rows, desc="augment"):
        with Image.open(resolve(r["path"])) as im:
            base = im.convert("RGB")
        stem = Path(r["path"]).stem
        for name in args.variants:
            out = VARIANTS[name](base)
            dst = out_dir / name / r["split"] / f"{stem}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.save(dst, format="PNG")  # 압축 흔적은 이미 픽셀에 남아 있으므로 무손실로 저장
            out_rows.append({**r, "path": rel(dst), "variant": name})

    out_manifest = resolve(args.out_manifest) if args.out_manifest else resolve(args.manifest).with_name("augmented.csv")
    write_manifest(out_rows, out_manifest)
    print(f"✅ 원본 {len(rows)}장 × 변형 {len(args.variants)}종 → 총 {len(out_rows)}줄")
    print(f"   manifest → {rel(out_manifest)}")


if __name__ == "__main__":
    main()
