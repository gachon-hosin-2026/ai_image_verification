# 2단계 — 형식·크기 통일 (지름길 학습 방지)
# 1. 실사는 JPEG+EXIF, AI 는 PNG+EXIF 없음인 경우가 많아서 그대로 학습하면 "파일 형식"으로 구분하는 법을 배움
# 2. 그래서 모든 이미지를 RGB → 가운데 정사각형 자르기 → 같은 크기 → 메타데이터 없는 PNG 로 저장
# 3. 큰 이미지는 리사이즈 대신 '잘라서' 크기를 맞춤 (리사이즈하면 생성 흔적이 흐려짐)
#    작은 이미지만 어쩔 수 없이 확대하고, resized 표시를 남김
# 4. 폰 사진의 EXIF 방향은 먼저 바로 세움 (서버 Stage 0 과 같은 규칙, 압축 품질은 회전 전에 읽음)
# 5. --jpeg-match Q (압축 편향 맞추기, "Fake or JPEG?" 논문 방식)
#    - GenImage 처럼 실사는 이미 JPEG, AI 는 PNG 인 데이터는 모델이 "압축 흔적 = 실사"를 배움
#    - 실사: 이미 품질 Q 로 압축된 JPEG 만 남김 (다른 품질·품질 모름·PNG 는 제외)
#    - AI: JPEG 이 아니면 원래 크기 그대로 품질 Q 로 압축한 뒤 자름 (실사와 같은 순서: 압축 → 자르기)
#          이미 JPEG 인 AI 는 품질이 Q 인 것만 남김 (두 번 압축 방지)
#    - 결과: 실사·AI 모두 "품질 Q 로 한 번 압축된 이미지"가 되어 압축이 정답 단서가 되지 않음
#
# 사용 예:
#   python scripts/02_normalize.py --manifest data/manifests/base.csv --out-dir data/processed/normalized
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import io
from collections import Counter

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABEL_REAL, exif_upright, jpeg_quality, read_manifest, rel, resolve, write_manifest  # noqa: E402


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


# 압축 편향 맞추기: 남길지 판단하고, 필요하면 JPEG 로 압축한 이미지를 돌려줌
# 반환: (이미지 또는 None=제외, 사유)
def match_jpeg(im: Image.Image, label: int, quality: int) -> tuple[Image.Image | None, str]:
    q = jpeg_quality(im)  # 품질은 원본 파일 정보로 (회전하면 압축 정보가 사라지므로 먼저)
    rgb = exif_upright(im).convert("RGB")
    if label == LABEL_REAL:
        if q is None:
            return None, "실사-JPEG아님·품질모름"
        return (rgb, "실사-유지") if q == quality else (None, f"실사-품질{q}")
    if q is not None:  # 이미 JPEG 인 AI
        return (rgb, "AI-JPEG유지") if q == quality else (None, f"AI-JPEG품질{q}")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)  # 원래 크기 그대로 압축
    buf.seek(0)
    with Image.open(buf) as j:
        return j.convert("RGB"), "AI-압축"


# 저장 파일 이름
# 1. 기본은 group_id (원본 1장 = 그룹 1개인 데이터, 예: Tiny-GenImage)
# 2. 한 그룹에 원본이 여러 장이면(예: RAISE 실사 1장 + 같은 장면의 Synthbuster AI 6장, 폰 사진 1장의 편향 제거 5버전)
#    group_id 만 쓰면 서로 덮어써서 라벨이 다른 줄이 같은 파일을 가리킴 → 출처·생성기·원본 이름을 붙여 구분
def out_name(r: dict[str, str], shared: set[tuple[str, str]]) -> str:
    gid = r["group_id"].replace("/", "__")
    if (r["split"], r["group_id"]) not in shared:
        return gid
    return f"{gid}__{r['source']}_{r['generator']}_{Path(r['path']).stem}".replace("/", "__")


# manifest 의 이미지를 RGB·정사각형·같은 크기 PNG 로 맞춰 저장 → 새 manifest
def main() -> None:
    ap = argparse.ArgumentParser(description="형식·크기 통일, 메타데이터 제거")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", default="data/processed/normalized")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out-manifest", default=None, help="기본: 입력 manifest 옆 normalized.csv")
    ap.add_argument("--jpeg-match", type=int, default=None, metavar="Q",
                    help="압축 편향 맞추기: 실사는 품질 Q JPEG 만, AI 는 품질 Q 로 압축 (GenImage 는 96 권장)")
    args = ap.parse_args()

    rows = read_manifest(resolve(args.manifest))
    cnt = Counter((r["split"], r["group_id"]) for r in rows)
    shared = {k for k, n in cnt.items() if n > 1}  # 원본이 여러 장인 그룹
    out_dir = resolve(args.out_dir)
    out_rows, skipped, upscaled = [], 0, 0
    reasons: Counter = Counter()

    for r in tqdm(rows, desc="normalize"):
        src = resolve(r["path"])
        try:
            with Image.open(src) as im:
                if args.jpeg_match:
                    img, why = match_jpeg(im, int(r["label"]), args.jpeg_match)
                    reasons[why] += 1
                    if img is None:
                        continue
                else:
                    img = exif_upright(im).convert("RGB")
        except Exception as e:  # 깨진 파일은 건너뜀
            print(f"⚠️ 건너뜀 {src}: {e}")
            skipped += 1
            continue
        img, resized = center_square(img, args.size)
        upscaled += resized

        dst = out_dir / r["split"] / f"{out_name(r, shared)}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, format="PNG")  # info 를 넘기지 않으므로 EXIF 등 메타데이터는 저장되지 않음

        out_rows.append({**r, "path": rel(dst), "variant": "orig"})

    out_manifest = resolve(args.out_manifest) if args.out_manifest else resolve(args.manifest).with_name("normalized.csv")
    write_manifest(out_rows, out_manifest)
    print(f"✅ {len(out_rows)}장 저장 → {rel(out_dir)}  (건너뜀 {skipped}, 작아서 확대 {upscaled})")
    print(f"   manifest → {rel(out_manifest)}")
    if args.jpeg_match:
        print(f"   압축 맞추기 (품질 {args.jpeg_match}):")
        for why, n in sorted(reasons.items()):
            print(f"     {why:<16} {n:>6}")
        # 세트·라벨별 남은 개수 (실사가 많이 빠져서 한쪽으로 쏠리지 않았는지 확인)
        c = Counter((r["split"], int(r["label"]) == LABEL_REAL) for r in out_rows)
        for split in "ABCD":
            if c[(split, True)] or c[(split, False)]:
                print(f"   세트 {split}: 실사 {c[(split, True)]:>6}  AI {c[(split, False)]:>6}")
    if upscaled > len(out_rows) * 0.2:
        print("⚠️ 확대된 이미지가 20% 를 넘습니다. 확대 흔적이 실사/AI 한쪽에 몰려 있지 않은지 확인하세요.")


if __name__ == "__main__":
    main()
