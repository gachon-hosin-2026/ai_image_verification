# 11단계 — 원본 해상도 메타 분류기 데이터 만들기 (FODB 폰 원본 + Synthbuster 생성기 원본)
# 배경: exp014~017 은 세트 C·D 에서는 좋아졌지만 실환경·OpenFake 에서 실사 오탐이 늘었음
#       → 학습 사진(짧은 변 256, 전부 PNG, EXIF 없음)과 실제 사진(1000~3000px JPEG, 폰 원본은 EXIF 있음)이 너무 달랐음
#       → 리사이즈·형식 변환 없이 원본 그대로 + 메신저 사본은 실사·AI 에 똑같이 만들어 씀
# 1. 실사: FODB 폰 27대 × 143 장면의 orig (카메라 원본 JPEG, EXIF 있음)
#    → 실제 업로드에서도 EXIF 가 없는 원본이 있으므로 일부(--strip-frac)는 EXIF 만 빼서 저장 (픽셀·압축은 그대로, APP1 조각만 제거)
# 2. AI: Synthbuster (Raise-1k 설명으로 만든 생성기 원본). glide(256px) 는 너무 작아 뺌
#    → dalle3·firefly 는 학습에 안 쓰고 세트 D(처음 보는 생성기) 로만 씀
#    → PNG 원본 일부(--ai-jpeg-frac)는 품질 85~95 JPEG 로 다시 저장 (실제 AI 사진의 절반 이상이 JPEG: 실환경 49%, OpenFake 65%)
# 3. 변형 (실사·AI 모두 같은 함수로 만듦 → 처리 방식 차이로 구분하는 것을 막음)
#    orig: 위 1·2 그대로 / wa: 긴 변 1600 + JPEG 70 (FODB 의 실제 WhatsApp 사본 측정값) / fb: 긴 변 960 + JPEG 55 (Facebook 측정값)
#    → 메신저 사본에는 EXIF 를 넣지 않음 (실제 메신저도 지움)
# 4. 세트: 실사는 장면 번호, AI 는 Raise 이미지 이름으로 나눔 → 같은 장면·같은 원본이 B 와 C 에 같이 들어가지 않음
#    B(메타 학습) 60% / C(시험) 40%, D = dalle3·firefly 중 C 쪽 이름만
#    → FODB 의 진짜 SNS 사본(whatsapp·facebook·instagram·telegram·twitter)은 실사에만 있어서 학습에 안 넣음
#      → --real-sns 로 C 장면의 진짜 사본을 split "S" 로 따로 넣음 (실사만, 평가할 때 C AI 와 섞어서 봄)
# 5. 사진 파일은 --out 폴더(저장소 밖, 예: D:/ai_verif_data/native)에 쓰고, manifest 는 --manifest 에 씀
#    → 데이터 라이선스상 재배포 금지 (FODB·Synthbuster 모두 비상업 연구용) → 사진·manifest 모두 커밋 금지
#
# 사용 예 (ml/ 폴더):
#   python scripts/11_build_native.py --fodb D:/ai_verif_data/fodb/data --synth D:/ai_verif_data/synthbuster/synthbuster \
#     --out D:/ai_verif_data/native --manifest artifacts/native/manifest.csv --real-sns
from __future__ import annotations

import argparse
import hashlib
import io
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

from common import LABEL_AI, LABEL_REAL, SPLIT_META, SPLIT_TEST, SPLIT_UNSEEN, resolve, write_manifest  # noqa: E402

TRAIN_GENS = ["dalle2", "midjourney-v5", "stable-diffusion-xl", "stable-diffusion-2", "stable-diffusion-1-4",
              "stable-diffusion-1-3"]
UNSEEN_GENS = ["dalle3", "firefly"]
SNS = ["whatsapp", "facebook", "instagram", "telegram", "twitter"]
VARIANTS = {"wa": (1600, 70), "fb": (960, 55)}  # 이름: (긴 변, JPEG 품질)
SPLIT_REAL_SNS = "S"


# 이름 → 0~1 고정 난수 (실행할 때마다 같은 세트·같은 선택)
def unit(key: str) -> float:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_of(key: str, b_frac: float) -> str:
    return SPLIT_META if unit("split:" + key) < b_frac else SPLIT_TEST


# JPEG 에서 EXIF(APP1 "Exif") 조각만 빼기 → 픽셀·양자화 표는 그대로 (다시 압축하지 않음)
def strip_exif(raw: bytes) -> bytes:
    if raw[:2] != b"\xff\xd8":
        return raw
    out, i = bytearray(b"\xff\xd8"), 2
    while i + 4 <= len(raw) and raw[i] == 0xFF:
        marker = raw[i + 1]
        if marker == 0xDA:  # 스캔 시작 → 나머지는 그대로
            break
        size = int.from_bytes(raw[i + 2:i + 4], "big")
        seg = raw[i:i + 2 + size]
        if not (marker == 0xE1 and seg[4:10] == b"Exif\x00\x00"):
            out += seg
        i += 2 + size
    return bytes(out + raw[i:])


# 메신저 흉내: 긴 변 max_side 로 줄이고(이미 작으면 그대로) JPEG quality, EXIF 없음
def messenger(img: Image.Image, max_side: int, quality: int) -> bytes:
    img = img.convert("RGB")
    s = max_side / max(img.size)
    if s < 1:
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# 한 원본 → (orig 파일, wa, fb) 저장 후 manifest 줄 목록
def make(job: dict) -> list[dict]:
    src, out, name = Path(job["src"]), Path(job["out"]), job["name"]
    raw = src.read_bytes()
    rows = []
    # orig
    if job["label"] == LABEL_REAL:
        if job["strip"]:
            raw_o, ext = strip_exif(raw), ".jpg"
        else:
            raw_o, ext = None, None  # 원본 파일을 그대로 가리킴 (복사 안 함)
    else:
        if job["to_jpeg"] and src.suffix.lower() == ".png":
            buf = io.BytesIO()
            Image.open(io.BytesIO(raw)).convert("RGB").save(buf, format="JPEG", quality=job["q"])
            raw_o, ext = buf.getvalue(), ".jpg"
        else:
            raw_o, ext = None, None
    if raw_o is None:
        path_o = src
    else:
        path_o = out / "orig" / (name + ext)
        path_o.parent.mkdir(parents=True, exist_ok=True)
        if not path_o.exists():
            path_o.write_bytes(raw_o)
    rows.append({**job["row"], "path": path_o.as_posix(), "variant": "orig"})
    # 메신저 사본 (원본 파일에서 만듦 → EXIF 빼기·JPEG 변환과 상관없이 같은 픽셀에서 출발)
    img = Image.open(io.BytesIO(raw))
    img.load()
    for v, (side, q) in VARIANTS.items():
        p = out / v / (name + ".jpg")
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_bytes(messenger(img, side, q))
        rows.append({**job["row"], "path": p.as_posix(), "variant": v})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="원본 해상도 메타 분류기 데이터 (FODB + Synthbuster)")
    ap.add_argument("--fodb", required=True, help="FODB 를 푼 폴더 (D01_... 기기 폴더들이 있는 곳)")
    ap.add_argument("--synth", required=True, help="Synthbuster 를 푼 폴더 (생성기 폴더들이 있는 곳)")
    ap.add_argument("--out", required=True, help="만든 사진을 쓸 폴더 (저장소 밖)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--b-frac", type=float, default=0.6)
    ap.add_argument("--ai-per-gen", type=int, default=650, help="학습 생성기마다 쓸 장수 (실사 수와 비슷하게)")
    ap.add_argument("--unseen-per-gen", type=int, default=400, help="D 생성기마다 쓸 장수 (C 쪽 이름 중)")
    ap.add_argument("--strip-frac", type=float, default=0.25, help="실사 orig 중 EXIF 를 뺄 비율")
    ap.add_argument("--ai-jpeg-frac", type=float, default=0.5, help="AI PNG 원본 중 JPEG 로 다시 저장할 비율")
    ap.add_argument("--real-sns", action="store_true", help="C 장면의 FODB 진짜 SNS 사본을 split S 로 추가")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    fodb, synth, out = Path(args.fodb), Path(args.synth), Path(args.out)
    jobs, extra = [], []

    # 실사
    for dev in sorted(p for p in fodb.iterdir() if p.is_dir() and p.name.startswith("D")):
        for f in sorted((dev / "orig").glob("*.jpg")):
            scene = f.stem.rsplit("_", 1)[-1]
            split = split_of("scene" + scene, args.b_frac)
            name = f"real_{f.stem}"
            row = {"label": LABEL_REAL, "source": "fodb", "generator": dev.name, "group_id": f"fodb/scene{scene}",
                   "split": split}
            jobs.append({"src": str(f), "out": str(out / split), "name": name, "label": LABEL_REAL, "row": row,
                         "strip": unit("strip:" + name) < args.strip_frac, "to_jpeg": False, "q": 0})
            if args.real_sns and split == SPLIT_TEST:
                for sns in SNS:
                    g = dev / sns / f.name.replace("_orig_", f"_{sns}_")
                    if g.exists():
                        extra.append({**row, "split": SPLIT_REAL_SNS, "path": g.as_posix(), "variant": f"real_{sns}"})

    # AI
    for gen in TRAIN_GENS + UNSEEN_GENS:
        files = sorted(f for f in (synth / gen).iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        rnd = random.Random("pick:" + gen)
        rnd.shuffle(files)
        if gen in UNSEEN_GENS:
            files = [f for f in files if split_of("raise" + f.stem, args.b_frac) == SPLIT_TEST][: args.unseen_per_gen]
        else:
            files = files[: args.ai_per_gen]
        for f in files:
            split = SPLIT_UNSEEN if gen in UNSEEN_GENS else split_of("raise" + f.stem, args.b_frac)
            name = f"ai_{gen}_{f.stem}"
            row = {"label": LABEL_AI, "source": "synthbuster", "generator": gen, "group_id": f"raise/{f.stem}",
                   "split": split}
            jobs.append({"src": str(f), "out": str(out / split), "name": name, "label": LABEL_AI, "row": row,
                         "strip": False, "to_jpeg": unit("jpeg:" + name) < args.ai_jpeg_frac,
                         "q": 85 + int(unit("q:" + name) * 11)})

    print(f"원본 {len(jobs)}장 (실사 {sum(j['label'] == LABEL_REAL for j in jobs)} / AI "
          f"{sum(j['label'] == LABEL_AI for j in jobs)}) → 변형 {1 + len(VARIANTS)}개씩, 프로세스 {args.workers}개")
    rows: list[dict] = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(make, jobs, chunksize=8), 1):
            rows += r
            if i % 1000 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    rows += extra
    man = resolve(args.manifest)
    man.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(rows, man)
    from collections import Counter
    c = Counter((r["split"], r["label"]) for r in rows)
    print("세트·라벨별 줄 수:", dict(sorted(c.items())))
    print(f"저장: {man}")


if __name__ == "__main__":
    main()
