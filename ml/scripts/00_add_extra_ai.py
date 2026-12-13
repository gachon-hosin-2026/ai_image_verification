"""
exp020 — CoReBench + Qwen-Image-Bench AI 이미지를 학습 목록(base.csv)에 같은 편향 제거로 추가

- 입력: data/manifests/extra_ai_raw.csv (00_get_extra_ai.py)
- 처리: exp011 편향 제거 v2 와 같음 (원래 손실 압축이 아닌 PNG 는 90% 이전 JPEG 흔적 → 짧은 변 256~320 축소 → 80% JPEG)
        Qwen-Image-Bench 의 JPG (Seedream·Qwen-Image 등) 는 원래 손실 압축 → 이전 흔적은 안 만듦
- 세트: 프롬프트(group_id) 해시로 A 75% · B 10% · C 15%
        같은 프롬프트로 만든 사진은 모델이 달라도 모두 같은 세트 → 장면을 외워서 맞히는 누수 없음
        C = "학습한 최신 생성기를 새 장면에서도 잡나" 시험 (팀 폴더를 늘리기 어려워 데이터셋을 나눠 시험으로 씀)
- base.csv 의 source=corebench·qwenbench 줄은 교체 (다시 실행해도 중복 없음)
- 실사는 없음 (두 데이터셋 모두 AI 만) → 실사 판정이 나빠지는지 DOCCI·팀 폴더로 꼭 확인

사용: python scripts/00_add_extra_ai.py --pre-jpeg-prob 0.9
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ML_DIR, read_manifest, rel, resolve, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("prep", Path(__file__).with_name("00_prepare_debias.py"))
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)

Image.MAX_IMAGE_PIXELS = None
SOURCES = {"corebench", "qwenbench"}


# 프롬프트(group_id) 해시 → A·B·C (같은 프롬프트는 모델이 달라도 같은 세트)
def split_of(group_id: str, seed: int, b: float, c: float) -> str:
    x = int(hashlib.sha256(f"{seed}:extra:{group_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "C" if x < c else ("B" if x < c + b else "A")


# 받은 사진 → 편향 제거 → base.csv
def main() -> None:
    ap = argparse.ArgumentParser(description="CoReBench·Qwen-Image-Bench → 편향 제거 → base.csv (exp020)")
    ap.add_argument("--raw-manifest", default="data/manifests/extra_ai_raw.csv")
    ap.add_argument("--manifest", default="data/manifests/base.csv")
    ap.add_argument("--out-dir", default="data/raw/extra_ai_debias")
    ap.add_argument("--b-frac", type=float, default=0.10)
    ap.add_argument("--c-frac", type=float, default=0.15)
    ap.add_argument("--short-min", type=int, default=256)
    ap.add_argument("--short-max", type=int, default=320)
    ap.add_argument("--jpeg-prob", type=float, default=0.8)
    ap.add_argument("--q-min", type=int, default=70)
    ap.add_argument("--q-max", type=int, default=95)
    ap.add_argument("--pre-jpeg-prob", type=float, default=0.9)
    ap.add_argument("--pre-q-min", type=int, default=75)
    ap.add_argument("--pre-q-max", type=int, default=97)
    ap.add_argument("--pre-scale-max", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    raw = read_manifest(resolve(a.raw_manifest))
    raw = list({r["path"]: r for r in raw}.values())
    print(f"{a.raw_manifest}: {len(raw)}장")
    out_dir = ML_DIR / a.out_dir

    def work(r):
        f = resolve(r["path"])
        if not f.exists():
            return None, "없음"
        try:
            with Image.open(f) as im:
                lossy = im.format in prep.LOSSY
                stem = Path(r["path"]).stem
                data, ext, info = prep.debias(im, f"{r['source']}/{r['generator']}/{stem}", a, lossy_src=lossy)
        except Exception:  # noqa: BLE001
            return None, "읽기 실패"
        dst = out_dir / r["source"] / r["generator"] / f"{stem}{ext}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        row = {**r, "path": rel(dst), "split": split_of(r["group_id"], a.seed, a.b_frac, a.c_frac), "variant": "orig"}
        return (row, info), "ok"

    new, infos, why = [], [], Counter()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (res, st) in enumerate(ex.map(work, raw), 1):
            why[st] += 1
            if res:
                new.append(res[0])
                infos.append(res[1])
            if i % 5000 == 0:
                print(f"  {i}/{len(raw)}", flush=True)
    print(f"처리: {dict(why)}")
    manifest = resolve(a.manifest)
    old = [r for r in read_manifest(manifest) if r["source"] not in SOURCES]
    write_manifest(old + new, manifest)

    by = Counter((r["source"], r["split"]) for r in new)
    print(f"\n{len(new)}장 추가 → {rel(manifest)} (전체 {len(old) + len(new)}줄)")
    for s in sorted(SOURCES):
        print(f"  {s}: " + " · ".join(f"{sp} {by[(s, sp)]}" for sp in "ABC"))
    gens = Counter((r["source"], r["generator"]) for r in new)
    print("  생성기별: " + ", ".join(f"{g} {n}" for (_, g), n in sorted(gens.items())))
    sh = np.array([i["short"] for i in infos]); qs = np.array([i["q"] for i in infos]); hs = np.array([i.get("hist", 0) for i in infos])
    print(f"  편향 점검 (AI): 짧은 변 중앙값 {np.median(sh):.0f} · JPEG 비율 {np.mean(qs > 0):.0%}"
          f" · JPEG 품질 중앙값 {np.median(qs[qs > 0]) if (qs > 0).any() else 0:.0f} · 이전 압축 이력 {np.mean(hs):.0%}")
    summ = ML_DIR / "data/raw/PREPARE_SUMMARY.json"
    s = json.loads(summ.read_text(encoding="utf-8")) if summ.exists() else {}
    s["extra_ai"] = {"rows": len(new), "status": dict(why), "splits": {f"{k[0]}-{k[1]}": v for k, v in by.items()}}
    summ.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
