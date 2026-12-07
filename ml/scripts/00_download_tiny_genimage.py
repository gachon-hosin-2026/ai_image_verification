# 0단계 — Tiny-GenImage 내려받기 (Hugging Face: TheKernel01/Tiny-GenImage, CC BY-NC-SA 4.0)
# 1. 이미지를 다시 저장(재인코딩)하지 않고 '원래 파일 바이트 그대로' 저장함
#    → 실사 JPEG 의 압축 정보(양자화 표)가 보존돼야 02_normalize --jpeg-match 가 품질을 알아낼 수 있음
# 2. 생성기별로 정해진 장수만 저장 (기본 1,200장, 전체 약 8.4GB 를 다 받지 않아도 됨)
# 3. 저장 위치: data/raw/real/tiny_genimage/, data/raw/ai/<생성기>/  (exp000 과 같은 구조)
#
# 사용 예:
#   pip install datasets
#   python scripts/00_download_tiny_genimage.py --per-class 1200
#   python scripts/00_download_tiny_genimage.py --per-class 1200 --real-per-class 3600
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import rel, resolve  # noqa: E402

REPO = "TheKernel01/Tiny-GenImage"
# generator 번호 → 폴더 이름 (데이터셋 카드 기준. 0 = 실사)
GENERATORS = {0: "real", 1: "adm", 2: "biggan", 3: "glide", 4: "midjourney", 5: "sd14", 6: "sd15", 7: "vqdm", 8: "wukong"}


# 파일 앞부분 바이트로 확장자 판별 (원본 형식 그대로 저장하기 위해)
def guess_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


# 원하는 생성기 사진만 클래스별 개수만큼 저장
def save_rows(rows, out_root: Path, per_class: int, real_per_class: int, split_name: str, want: set[str]) -> Counter:
    saved: Counter = Counter()
    for i, row in enumerate(rows):
        gen = GENERATORS.get(int(row["generator"]), f"gen{row['generator']}")
        if gen not in want:
            continue
        limit = real_per_class if gen == "real" else per_class
        if saved[gen] >= limit:
            if all(saved[g] >= (real_per_class if g == "real" else per_class) for g in want):
                break
            continue
        img = row["image"]
        data = img.get("bytes") if isinstance(img, dict) else None
        if not data:
            continue  # 바이트가 없으면 (경로만 있는 경우) 건너뜀
        folder = out_root / ("real/tiny_genimage" if gen == "real" else f"ai/{gen}")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{split_name}_{i:06d}{guess_ext(data)}").write_bytes(data)  # 원본 바이트 그대로
        saved[gen] += 1
    return saved


# Hugging Face 에서 받아서 split 별로 저장
def main() -> None:
    ap = argparse.ArgumentParser(description="Tiny-GenImage 원본 바이트 그대로 내려받기")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--split", default="train", help="train / validation")
    ap.add_argument("--per-class", type=int, default=1200, help="AI 생성기별 장수")
    ap.add_argument("--real-per-class", type=int, default=3600, help="실사 장수")
    ap.add_argument("--generators", nargs="*", default=list(GENERATORS.values()),
                    help=f"받을 생성기 (기본: 전부) {list(GENERATORS.values())}")
    args = ap.parse_args()

    from datasets import Image as HFImage
    from datasets import load_dataset

    # streaming=True: 전체를 받지 않고 필요한 만큼만 읽음 / decode=False: 이미지를 풀지 않고 바이트 그대로
    ds = load_dataset(REPO, split=args.split, streaming=True).cast_column("image", HFImage(decode=False))
    out_root = resolve(args.out)
    saved = save_rows(ds, out_root, args.per_class, args.real_per_class, args.split, set(args.generators))

    print(f"✅ 저장 위치: {rel(out_root)}")
    for g in args.generators:
        print(f"  {g:<12} {saved[g]:>6}")
    print("다음: 01_build_manifest.py → 02_normalize.py --jpeg-match 96 (ml/README 참고)")


if __name__ == "__main__":
    main()
