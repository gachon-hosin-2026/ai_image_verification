"""
exp014 — OpenFake 학습 분할(train·validation)을 기존 학습 데이터(base.csv)에 같은 편향 제거로 추가

배경: exp013 은 최신 상용 생성기에 약함 (OpenFake test: GPT Image 2 52%, Nano Banana Pro 58%, Seedream 5 54%, Flux.2 31%)
      → 학습 생성기가 대부분 2023년 이전 (Synthbuster, Tiny-GenImage) 이라서
해결: OpenFake 의 core/train (학습용 생성기) 과 core/validation 을 학습 데이터에 섞음
      OpenFake core/test 는 "학습에 없는 생성기(held-out)" 로만 만들어져 있어 train 과 생성기가 겹치지 않음
         → test 는 계속 "처음 보는 최신 생성기" 공정한 시험으로 남음 (eval_service.py, 팀 공용)
      supplement_* 설정은 test 생성기(Flux.2 Klein, Z-Image Turbo 등)가 섞여 있어 쓰지 않음

처리 (exp011 편향 제거 v2 와 똑같이 → 출처가 달라도 크기·압축으로 구분 못 하게)
  1. 짧은 변이 --min-short(기본 320) 보다 작은 원본은 뺌 → 축소를 안 거친 "축소 흔적 없음" 꼼수 방지 (LAION 작은 웹 사진)
  2. 원래 손실 압축이 아닌 원본(AI PNG)에 90% 확률로 이전 JPEG 흔적 → 짧은 변 256~320 무작위 축소 → 80% 무작위 JPEG
  3. 실사도 AI 도 사진마다 1버전 (OpenFake 는 장수가 충분해서 폰 사진처럼 여러 버전을 만들지 않음)

세트
  - core/train 에서 받은 사진 → A (학습)
  - core/validation 에서 받은 사진 → B(판단층 설정 고르기) 와 C(시험) 에 반씩 (row_id 해시)
  - 같은 사진(row_id)은 한 세트에만 → group_id = openfake/<row_id>

사용 예 (ml/ 폴더, 먼저 00_download_openfake.py 로 train·validation 을 받아 둠)
  python scripts/00_download_openfake.py --config core --split train --per-model 300 --per-real 3000 --max-gb 30 --manifest data/manifests/openfake_train.csv
  python scripts/00_download_openfake.py --config core --split validation --per-model 80 --per-real 800 --max-gb 6 --manifest data/manifests/openfake_val.csv
  python scripts/00_add_openfake_train.py --pre-jpeg-prob 0.9     # → data/manifests/base.csv 에 source=openfake 줄 추가 (다시 실행하면 교체)

라이선스: OpenFake CC BY-NC 4.0 (비상업 연구·교육용), 이미지는 Git 에 올리지 않음
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABEL_REAL, ML_DIR, read_manifest, rel, resolve, write_manifest  # noqa: E402

# 00_prepare_debias.py 의 편향 제거 함수를 그대로 씀 (exp011 과 같은 처리)
_spec = importlib.util.spec_from_file_location("prep", Path(__file__).with_name("00_prepare_debias.py"))
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)

Image.MAX_IMAGE_PIXELS = None
SOURCE = "openfake"


# 파일 이름에 쓸 수 없는 글자 제거
def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80] or "x"


# validation 사진을 B 와 C 에 반씩 (같은 row_id 는 항상 같은 세트)
def val_split(group_id: str, seed: int, test_frac: float) -> str:
    x = int(hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "C" if x < test_frac else "B"


# train·validation 사진 → 편향 제거 → base.csv
def main() -> None:
    ap = argparse.ArgumentParser(description="OpenFake train·validation → 편향 제거 → base.csv 에 추가 (exp014)")
    ap.add_argument("--train-manifest", default="data/manifests/openfake_train.csv")
    ap.add_argument("--val-manifest", default="data/manifests/openfake_val.csv")
    ap.add_argument("--manifest", default="data/manifests/base.csv", help="추가할 학습 목록 (source=openfake 줄은 교체)")
    ap.add_argument("--out-dir", default="data/raw/openfake_debias")
    ap.add_argument("--val-test-frac", type=float, default=0.5, help="validation 중 C(시험)로 보낼 비율, 나머지는 B")
    ap.add_argument("--min-short", type=int, default=320, help="짧은 변이 이보다 작은 원본은 뺌")
    ap.add_argument("--short-min", type=int, default=256)
    ap.add_argument("--short-max", type=int, default=320)
    ap.add_argument("--jpeg-prob", type=float, default=0.8)
    ap.add_argument("--q-min", type=int, default=70)
    ap.add_argument("--q-max", type=int, default=95)
    ap.add_argument("--pre-jpeg-prob", type=float, default=0.9, help="exp011 과 같게 0.9")
    ap.add_argument("--pre-q-min", type=int, default=75)
    ap.add_argument("--pre-q-max", type=int, default=97)
    ap.add_argument("--pre-scale-max", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    src_rows: list[tuple[dict, str]] = []
    for path, kind in ((a.train_manifest, "train"), (a.val_manifest, "val")):
        p = resolve(path)
        if not p.exists():
            sys.exit(f"{path} 가 없습니다. 00_download_openfake.py --split {'train' if kind == 'train' else 'validation'} 를 먼저 실행하세요.")
        rows = read_manifest(p)
        seen = set()
        for r in rows:  # 같은 사진 줄이 두 번 있으면 하나만
            if r["path"] not in seen:
                seen.add(r["path"])
                src_rows.append((r, kind))
        print(f"{path}: {len(seen)}장")

    out_dir = ML_DIR / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    def work(item):
        r, kind = item
        real = int(r["label"]) == LABEL_REAL
        gen = r["generator"]
        f = resolve(r["path"])
        if not f.exists():
            return None, "없음"
        try:
            with Image.open(f) as im:
                lossy = im.format in prep.LOSSY
                if min(im.size) < a.min_short:
                    return None, "작음"
                stem = safe(Path(r["path"]).stem)
                data, ext, info = prep.debias(im, f"{SOURCE}/{gen}/{stem}", a, lossy_src=lossy)
        except Exception:
            return None, "읽기 실패"
        folder = out_dir / ("real" if real else "ai") / safe(gen)
        folder.mkdir(parents=True, exist_ok=True)
        dst = folder / f"{stem}{ext}"
        dst.write_bytes(data)
        gid = r["group_id"] or f"openfake/{stem}"
        split = "A" if kind == "train" else val_split(gid, a.seed, a.val_test_frac)
        row = {"path": rel(dst), "label": r["label"], "source": SOURCE,
               "generator": f"real-{gen}" if real else gen, "group_id": gid, "split": split, "variant": "orig"}
        return (row, {**info, "real": real}), "ok"

    new_rows, infos, why = [], [], Counter()
    with ThreadPoolExecutor(a.workers) as ex:
        for res, status in ex.map(work, src_rows):
            why[status] += 1
            if res:
                new_rows.append(res[0])
                infos.append(res[1])
    print(f"처리: {dict(why)}  (없음 = manifest 에는 있는데 파일이 없음, 작음 = 짧은 변 < {a.min_short})")
    if not new_rows:
        sys.exit("추가할 사진이 없습니다.")

    manifest = resolve(a.manifest)
    old = [r for r in read_manifest(manifest) if r["source"] != SOURCE] if manifest.exists() else []
    write_manifest(old + new_rows, manifest)

    # 요약: 세트 × 실사/AI, 생성기별 장수
    by = Counter((r["split"], "실사" if int(r["label"]) == LABEL_REAL else "AI") for r in new_rows)
    print(f"\nOpenFake {len(new_rows)}장 추가 → {rel(manifest)} (전체 {len(old) + len(new_rows)}줄)")
    print("  세트별: " + " · ".join(f"{s} 실사 {by[(s, '실사')]} / AI {by[(s, 'AI')]}" for s in "ABC"))
    gens = Counter(r["generator"] for r in new_rows)
    print("  출처·생성기별: " + ", ".join(f"{g} {n}" for g, n in sorted(gens.items(), key=lambda x: -x[1])))

    # 편향 점검: 실사·AI 의 크기·압축 통계가 비슷해야 정상 (다르면 지름길이 생김)
    for lab in (True, False):
        sel = [i for i in infos if i["real"] == lab]
        if not sel:
            continue
        sh = np.array([i["short"] for i in sel]); qs = np.array([i["q"] for i in sel]); hs = np.array([i.get("hist", 0) for i in sel])
        print(f"  편향 점검 {'실사' if lab else 'AI  '}: 짧은 변 중앙값 {np.median(sh):.0f} · JPEG 비율 {np.mean(qs > 0):.0%}"
              f" · JPEG 품질 중앙값 {np.median(qs[qs > 0]) if (qs > 0).any() else 0:.0f} · 이전 압축 이력 {np.mean(hs):.0%}")

    summ_path = ML_DIR / "data/raw/PREPARE_SUMMARY.json"
    s = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
    s["openfake_train"] = {"rows": len(new_rows), "status": dict(why), "splits": {f"{k[0]}-{k[1]}": v for k, v in by.items()},
                           "generators": dict(gens), "min_short": a.min_short, "pre_jpeg_prob": a.pre_jpeg_prob}
    summ_path.parent.mkdir(parents=True, exist_ok=True)
    summ_path.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
