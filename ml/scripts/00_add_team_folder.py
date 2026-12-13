"""
exp023 — 팀 시험 폴더(team_test/realtest) 전체를 학습에 추가 (서비스용 최종판)

- ai·kakao-ai → AI, real·kakao-real → 실사 (팀원이 실제로 만든 앱 AI 사진 + 폰·카톡 사진)
- 폰 사진처럼 사진마다 편향 제거 --copies 버전 (크기·JPEG 품질이 다른 여러 버전), 모두 학습(A)
- 팀 폴더는 이제 시험으로 쓰지 않음 → 공정한 시험은 앱 AI 시험용 20%(team_test/app_ai_holdout) · OpenFake 학습 안 한 절반 등
- 결과: data/manifests/team_folder.csv (run_exp023.py 가 02·03 을 이 사진들만 돌린 뒤 학습 목록에 합침)
이미지는 팀 내부 자료 → Git 에 올리지 않음
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABEL_AI, LABEL_REAL, ML_DIR, rel, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("prep", Path(__file__).with_name("00_prepare_debias.py"))
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)
Image.MAX_IMAGE_PIXELS = None
SOURCE = "team_folder"
FOLDERS = {"ai": LABEL_AI, "kakao-ai": LABEL_AI, "real": LABEL_REAL, "kakao-real": LABEL_REAL}


# 팀 폴더 4개 → 사진마다 편향 제거 여러 버전 → team_folder.csv
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-test", required=True, help="team_test/realtest")
    ap.add_argument("--out-manifest", default="data/manifests/team_folder.csv")
    ap.add_argument("--out-dir", default="data/raw/team_folder_debias")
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

    out_dir = ML_DIR / a.out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    rows, why, infos = [], Counter(), []
    for folder, label in FOLDERS.items():
        src = Path(a.team_test) / folder
        files = sorted(p for p in src.rglob("*") if p.suffix.lower() in prep.EXTS and not p.name.startswith("."))
        for p in files:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            try:
                with Image.open(p) as im:
                    lossy = im.format in prep.LOSSY
                    im = ImageOps.exif_transpose(im).convert("RGB")
            except Exception as e:  # noqa: BLE001
                print(f"  읽기 실패 {p.name}: {e}")
                why["읽기 실패"] += 1
                continue
            stem = f"team_{folder}_{h[:12]}"
            gen = ("real-team" if label == LABEL_REAL else "team-app-ai") + ("-kakao" if folder.startswith("kakao") else "")
            for k in range(a.copies):
                b, ext, info = prep.debias(im, f"{SOURCE}/{stem}/{k}", a, lossy_src=lossy)
                dst = out_dir / folder / f"{stem}_v{k}{ext}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b)
                infos.append((label, info))
                rows.append({"path": rel(dst), "label": label, "source": SOURCE, "generator": gen,
                             "group_id": f"{SOURCE}/{h[:16]}", "split": "A", "variant": "orig"})
            why[folder] += 1
    write_manifest(rows, ML_DIR / a.out_manifest)
    print(f"사진 수 {dict(why)} → 학습 줄 {len(rows)} (사진 × {a.copies}버전) → {a.out_manifest}")
    for lab, nm in ((LABEL_REAL, "실사"), (LABEL_AI, "AI  ")):
        sel = [i for l, i in infos if l == lab]
        if sel:
            sh = np.array([i["short"] for i in sel]); qs = np.array([i["q"] for i in sel])
            print(f"   편향 점검 {nm}: 짧은 변 중앙값 {np.median(sh):.0f} · JPEG 비율 {np.mean(qs > 0):.0%} · 품질 중앙값 {np.median(qs[qs > 0]):.0f}")


if __name__ == "__main__":
    main()
