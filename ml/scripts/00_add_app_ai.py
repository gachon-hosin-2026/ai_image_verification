"""
exp022 — 팀원이 Gemini·ChatGPT "앱"으로 만든 최신 AI 사진(팀 Drive realtest/ai image)을 학습에 추가

배경: exp021 은 OpenFake·Reddit 97% 인데 팀 시험 폴더 AI 는 70%
      → 앱에서 만든 고해상도(2K) 사진 + 평범한 실사 장면(풍경·실내·음식·동물)이 학습 데이터에 거의 없음
처리
  1. 팀 시험 폴더(team_test/realtest)와 같은 사진은 뺌 (파일 바이트 해시 + 작은 그림 해시로 비슷한 사진까지)
  2. 사진 이름 해시로 20% 는 시험용(C)으로 떼어 원본을 team_test/app_ai_holdout 에 복사 → check_onnx 로 서버와 똑같이 시험
  3. 나머지(A)는 폰 사진처럼 편향 제거를 --copies 번 (크기·JPEG 품질이 다른 여러 버전, 같은 group_id → 같은 세트)
  4. 결과는 data/manifests/app_ai.csv (run_exp022.py 가 02·03 을 이 사진들만 돌린 뒤 학습 목록에 합침)
생성기 이름: Gemini_Generated_Image_* → gemini-app, 나머지(한글 제목 PNG = ChatGPT 저장 이름) → chatgpt-app
이미지는 팀 내부 자료 → Git 에 올리지 않음
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABEL_AI, ML_DIR, rel, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("prep", Path(__file__).with_name("00_prepare_debias.py"))
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)
Image.MAX_IMAGE_PIXELS = None
SOURCE = "app_ai"


# 16×16 흑백 평균 해시 (비슷한 사진 찾기용)
def ahash(im: Image.Image) -> np.ndarray:
    g = np.asarray(im.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32)
    return (g > g.mean()).ravel()


# 팀 시험과 같은 사진 빼기 → 20% 시험용 복사 → 80% 편향 제거 여러 버전
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Drive 'ai image' 폴더를 받은 곳")
    ap.add_argument("--team-test", required=True, help="팀 시험 폴더 (team_test/realtest) → 같은 사진 제외")
    ap.add_argument("--holdout-dir", required=True, help="시험용 20% 원본을 복사할 폴더")
    ap.add_argument("--out-manifest", default="data/manifests/app_ai.csv")
    ap.add_argument("--out-dir", default="data/raw/app_ai_debias")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--copies", type=int, default=10)
    ap.add_argument("--short-min", type=int, default=256)
    ap.add_argument("--short-max", type=int, default=320)
    ap.add_argument("--jpeg-prob", type=float, default=0.8)
    ap.add_argument("--q-min", type=int, default=70)
    ap.add_argument("--q-max", type=int, default=95)
    ap.add_argument("--pre-jpeg-prob", type=float, default=0.9)
    ap.add_argument("--pre-q-min", type=int, default=75)
    ap.add_argument("--pre-q-max", type=int, default=97)
    ap.add_argument("--pre-scale-max", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    files = sorted(p for p in Path(a.src).rglob("*") if p.suffix.lower() in prep.EXTS and not p.name.startswith("."))
    if not files:
        sys.exit(f"사진이 없어요: {a.src}")
    # 팀 시험 사진 지문
    test_bytes, test_hash = set(), []
    for p in Path(a.team_test).rglob("*"):
        if p.suffix.lower() in prep.EXTS:
            test_bytes.add(hashlib.sha256(p.read_bytes()).hexdigest())
            try:
                with Image.open(p) as im:
                    test_hash.append(ahash(ImageOps.exif_transpose(im)))
            except Exception:  # noqa: BLE001
                pass
    TH = np.array(test_hash) if test_hash else np.zeros((0, 256), bool)
    print(f"앱 AI 사진 {len(files)}장 · 팀 시험 사진 지문 {len(test_bytes)}장")

    hold = Path(a.holdout_dir)
    if hold.exists():
        shutil.rmtree(hold)
    hold.mkdir(parents=True)
    out_dir = ML_DIR / a.out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    rows, why, infos, seen = [], Counter(), [], set()
    for i, p in enumerate(files):
        data = p.read_bytes()
        h = hashlib.sha256(data).hexdigest()
        if h in test_bytes or h in seen:
            why["팀 시험과 같음/중복"] += 1
            continue
        seen.add(h)
        try:
            with Image.open(p) as im:
                lossy = im.format in prep.LOSSY
                im = ImageOps.exif_transpose(im).convert("RGB")
        except Exception:  # noqa: BLE001
            why["읽기 실패"] += 1
            continue
        if len(TH) and (TH != ahash(im)).sum(axis=1).min() <= 12:
            why["팀 시험과 비슷함"] += 1
            continue
        gen = "gemini-app" if p.name.lower().startswith("gemini") else "chatgpt-app"
        stem = f"appai{i:04d}_{h[:10]}"
        gid = f"{SOURCE}/{h[:16]}"
        x = int(hashlib.sha256(f"{a.seed}:appai:{h}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if x < a.test_frac:
            shutil.copy(p, hold / f"{gen}_{stem}{p.suffix.lower()}")
            why[f"시험 C ({gen})"] += 1
            continue
        for k in range(a.copies):
            b, ext, info = prep.debias(im, f"{SOURCE}/{stem}/{k}", a, lossy_src=lossy)
            dst = out_dir / gen / f"{stem}_v{k}{ext}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b)
            infos.append(info)
            rows.append({"path": rel(dst), "label": LABEL_AI, "source": SOURCE, "generator": gen,
                         "group_id": gid, "split": "A", "variant": "orig"})
        why[f"학습 A ({gen})"] += 1
        print(f"  {i + 1}/{len(files)} {im.size[0]}×{im.size[1]} {gen}", flush=True)

    write_manifest(rows, ML_DIR / a.out_manifest)
    print(f"\n{dict(why)}")
    print(f"   학습 줄 {len(rows)} (사진 × {a.copies}버전) → {a.out_manifest} · 시험 원본 → {hold}")
    if infos:
        sh = np.array([i["short"] for i in infos]); qs = np.array([i["q"] for i in infos])
        print(f"   편향 점검: 짧은 변 중앙값 {np.median(sh):.0f} · JPEG 비율 {np.mean(qs > 0):.0%} · 품질 중앙값 {np.median(qs[qs > 0]):.0f}")


if __name__ == "__main__":
    main()
