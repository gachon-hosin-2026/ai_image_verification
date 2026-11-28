# 2단계 — 형식·크기 통일 (지름길 학습 방지)
# 1. 실사는 JPEG+EXIF, AI 는 PNG+EXIF 없음인 경우가 많아서 그대로 학습하면 "파일 형식"으로 구분하는 법을 배움
# 2. 그래서 모든 이미지를 RGB → 가운데 정사각형 자르기 → 같은 크기 → 메타데이터 없는 PNG 로 저장
# 3. 큰 이미지는 리사이즈 대신 '잘라서' 크기를 맞춤 (리사이즈하면 생성 흔적이 흐려짐)
#    작은 이미지만 어쩔 수 없이 확대하고, resized 표시를 남김
#
# 사용 예:
#   python scripts/02_normalize.py --manifest data/manifests/base.csv --out-dir data/processed/normalized
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_manifest, rel, resolve, write_manifest  # noqa: E402


# 가운데 size×size 로 맞추기
# 1. 짧은 변이 size 이상이면 가운데를 잘라냄 (픽셀 그대로)
# 2. 짧은 변이 size 보다 작으면 짧은 변을 size 로 확대한 뒤 잘라냄
def center_square(img: Image.Image, size: int) -> tuple[Image.Image, bool]:
    w, h = img.size
    resized = False
    if min(w, h) < size:
        s = size / min(w, h)
        img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        w, h = img.size
        resized = True
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size)), resized


def main() -> None:
    ap = argparse.ArgumentParser(description="형식·크기 통일, 메타데이터 제거")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", default="data/processed/normalized")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out-manifest", default=None, help="기본: 입력 manifest 옆 normalized.csv")
    args = ap.parse_args()

    rows = read_manifest(resolve(args.manifest))
    out_dir = resolve(args.out_dir)
    out_rows, skipped, upscaled = [], 0, 0

    for r in tqdm(rows, desc="normalize"):
        src = resolve(r["path"])
        try:
            with Image.open(src) as im:
                img = im.convert("RGB")
        except Exception as e:  # 깨진 파일은 건너뜀
            print(f"⚠️ 건너뜀 {src}: {e}")
            skipped += 1
            continue
        img, resized = center_square(img, args.size)
        upscaled += resized

        dst = out_dir / r["split"] / f"{r['group_id'].replace('/', '__')}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, format="PNG")  # info 를 넘기지 않으므로 EXIF 등 메타데이터는 저장되지 않음

        out_rows.append({**r, "path": rel(dst), "variant": "orig"})

    out_manifest = resolve(args.out_manifest) if args.out_manifest else resolve(args.manifest).with_name("normalized.csv")
    write_manifest(out_rows, out_manifest)
    print(f"✅ {len(out_rows)}장 저장 → {rel(out_dir)}  (건너뜀 {skipped}, 작아서 확대 {upscaled})")
    print(f"   manifest → {rel(out_manifest)}")
    if upscaled > len(out_rows) * 0.2:
        print("⚠️ 확대된 이미지가 20% 를 넘습니다. 확대 흔적이 실사/AI 한쪽에 몰려 있지 않은지 확인하세요.")


if __name__ == "__main__":
    main()
