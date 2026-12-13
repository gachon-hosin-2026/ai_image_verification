"""
exp021 — "구할 수 있는 건 전부 학습": OpenFake 를 더 넣음 (같은 편향 제거 v2)

넣는 것
  1. openfake_test   : OpenFake core/test (최신 생성기 20종: GPT Image 2·1.5, Nano Banana Pro, Seedream 5, Midjourney 7,
                       Recraft v3, Halfmoon, Veo 3, Sora 2 … + 실사 DOCCI·ImageNet)
  2. openfake_reddit : OpenFake reddit/test (인터넷에 실제로 퍼진 실사·AI, 모두 JPEG)
  3. openfake (추가) : OpenFake core/train 에서 더 받은 상용 실사형 생성기 (gpt-image-1, Imagen, Nano Banana 2, Seedream 4 …)

시험을 공정하게 남기는 방법
  - 팀 공용 시험 목록(ai_image_verification/ml/data/manifests/openfake_core.csv · openfake_reddit.csv)의 사진은
    row_id 해시로 절반은 학습(A), 절반은 시험으로 남김 (--keep-frac) → 시험 절반은 학습에 절대 안 들어감
  - 새로 받은 사진 중 팀 시험 목록에 있는 사진은 뺌 (같은 사진이 학습·시험에 동시에 들어가지 않게)
  - 새로 받은 사진은 A 90% · B 10% (B = 기준값 고르기 검증용)
  - run_exp018.py 는 base.csv 를 보고 학습에 쓴 사진을 OpenFake 시험에서 자동으로 뺌

다시 실행하면 source=openfake_test·openfake_reddit 줄은 교체, source=openfake 추가분은 이미 있는 row_id 를 건너뜀
사용 (ml/ 폴더): python scripts/00_add_openfake_more.py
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
from common import LABEL_REAL, ML_DIR, read_manifest, rel, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("prep", Path(__file__).with_name("00_prepare_debias.py"))
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)

Image.MAX_IMAGE_PIXELS = None
NEW_SOURCES = {"openfake_test", "openfake_reddit"}


# 파일 이름에 쓸 수 없는 글자 제거
def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80] or "x"


# group_id 해시 → 0~1 (세트 나누기용, 다시 실행해도 같음)
def frac(tag: str, gid: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}:{tag}:{gid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


# 팀 시험 목록 사진: 시험으로 남길지 (run_exp018.py 도 같은 규칙을 base.csv 로 확인)
def keep_for_test(gid: str, seed: int, keep: float) -> bool:
    return frac("oftest", gid, seed) < keep


# 시험 목록 절반 + 새로 받은 사진 → 편향 제거 → base.csv
def main() -> None:
    ap = argparse.ArgumentParser(description="OpenFake test·reddit·train 추가분 → 편향 제거 → base.csv (exp021)")
    ap.add_argument("--repo-ml", default=str(ML_DIR), help="팀 시험 목록(openfake_core·reddit.csv)과 사진이 있는 ml 폴더")
    ap.add_argument("--manifest", default="data/manifests/base.csv")
    ap.add_argument("--out-dir", default="data/raw/openfake_debias")
    ap.add_argument("--keep-frac", type=float, default=0.5, help="팀 시험 목록 중 시험으로 남길 비율")
    ap.add_argument("--b-frac", type=float, default=0.10, help="새로 받은 사진 중 B(검증) 비율")
    ap.add_argument("--min-short", type=int, default=320)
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
    repo = Path(a.repo_ml)

    manifest = ML_DIR / a.manifest
    base = read_manifest(manifest)
    have_train = {r["group_id"] for r in base if r["source"] == "openfake"}

    # (원본 줄, 원본 파일 폴더, 새 source, 세트 정하는 방식)
    items: list[tuple[dict, Path, str, str]] = []
    team_test_ids: set[str] = set()
    for cfg, src in (("core", "openfake_test"), ("reddit", "openfake_reddit")):
        mf = repo / f"data/manifests/openfake_{cfg}.csv"
        if not mf.exists():
            sys.exit(f"{mf} 가 없어요")
        rows = list({r["path"]: r for r in read_manifest(mf)}.values())
        team_test_ids |= {r["group_id"] for r in rows}
        n_keep = 0
        for r in rows:
            if keep_for_test(r["group_id"], a.seed, a.keep_frac):
                n_keep += 1
            else:
                items.append((r, repo, src, "A"))
        print(f"팀 시험 {cfg}: {len(rows)}장 → 시험으로 남김 {n_keep} · 학습 {len(rows) - n_keep}")
        more = ML_DIR / f"data/manifests/openfake_{cfg}_more.csv"
        if more.exists():
            mrows = list({r["path"]: r for r in read_manifest(more)}.values())
            fresh = [r for r in mrows if r["group_id"] not in team_test_ids]
            items += [(r, ML_DIR, src, "AB") for r in fresh]
            print(f"새로 받은 {cfg}: {len(mrows)}장 (팀 시험과 겹쳐서 뺀 것 {len(mrows) - len(fresh)})")
        else:
            print(f"{rel(more)} 없음 (새로 받은 {cfg} 사진 없이 진행)")
    tr = ML_DIR / "data/manifests/openfake_train.csv"
    extra = [r for r in {r["path"]: r for r in read_manifest(tr)}.values() if r["group_id"] not in have_train]
    items += [(r, ML_DIR, "openfake", "A") for r in extra]
    print(f"OpenFake train 추가분: {len(extra)}장 (이미 학습 목록에 있는 {len(have_train)}장은 그대로)")

    out_dir = ML_DIR / a.out_dir

    def work(it):
        r, root, src, how = it
        real = int(r["label"]) == LABEL_REAL
        gen = r["generator"]
        f = root / r["path"]
        if not f.exists():
            return None, "없음"
        try:
            with Image.open(f) as im:
                lossy = im.format in prep.LOSSY
                if min(im.size) < a.min_short:
                    return None, "작음"
                stem = safe(Path(r["path"]).stem)
                data, ext, info = prep.debias(im, f"{src}/{gen}/{stem}", a, lossy_src=lossy)
        except Exception:  # noqa: BLE001
            return None, "읽기 실패"
        sub = "" if src == "openfake" else f"{src}/"
        dst = out_dir / f"{sub}{'real' if real else 'ai'}" / safe(gen) / f"{stem}{ext}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        gid = r["group_id"]
        split = "A" if how == "A" else ("B" if frac("ofmore", gid, a.seed) < a.b_frac else "A")
        row = {"path": rel(dst), "label": r["label"], "source": src,
               "generator": f"real-{gen}" if real else gen, "group_id": gid, "split": split, "variant": "orig"}
        return (row, {**info, "real": real}), "ok"

    new, infos, why = [], [], Counter()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (res, st) in enumerate(ex.map(work, items), 1):
            why[st] += 1
            if res:
                new.append(res[0])
                infos.append(res[1])
            if i % 2000 == 0:
                print(f"  {i}/{len(items)}", flush=True)
    print(f"처리: {dict(why)}  (작음 = 짧은 변 < {a.min_short})")

    new_paths = {r["path"] for r in new}
    old = [r for r in base if r["source"] not in NEW_SOURCES and r["path"] not in new_paths]
    write_manifest(old + new, manifest)
    by = Counter((r["source"], r["split"], "실사" if int(r["label"]) == LABEL_REAL else "AI") for r in new)
    print(f"\n{len(new)}장 추가 → {rel(manifest)} (전체 {len(old) + len(new)}줄)")
    for s in ("openfake_test", "openfake_reddit", "openfake"):
        print(f"  {s}: " + " · ".join(f"{sp} 실사 {by[(s, sp, '실사')]} / AI {by[(s, sp, 'AI')]}" for sp in "AB"))
    gens = Counter(r["generator"] for r in new)
    print("  생성기별: " + ", ".join(f"{g} {n}" for g, n in sorted(gens.items(), key=lambda x: -x[1])))
    for lab in (True, False):
        sel = [i for i in infos if i["real"] == lab]
        if sel:
            sh = np.array([i["short"] for i in sel]); qs = np.array([i["q"] for i in sel]); hs = np.array([i.get("hist", 0) for i in sel])
            print(f"  편향 점검 {'실사' if lab else 'AI  '}: 짧은 변 중앙값 {np.median(sh):.0f} · JPEG 비율 {np.mean(qs > 0):.0%}"
                  f" · JPEG 품질 중앙값 {np.median(qs[qs > 0]) if (qs > 0).any() else 0:.0f} · 이전 압축 이력 {np.mean(hs):.0%}")
    summ = ML_DIR / "data/raw/PREPARE_SUMMARY.json"
    s = json.loads(summ.read_text(encoding="utf-8")) if summ.exists() else {}
    s["openfake_more"] = {"rows": len(new), "status": dict(why), "keep_frac": a.keep_frac,
                          "splits": {"-".join(k): v for k, v in by.items()}}
    summ.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
