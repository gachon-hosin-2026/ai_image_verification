"""
exp020 — 최신 상용 생성기 AI 이미지 추가 받기 (T2I-CoReBench-Images + Qwen-Image-Bench)

1. T2I-CoReBench-Images (lioooox, apache-2.0): 1,080 프롬프트 × 모델 40개 × 프롬프트당 4장, 1024px PNG
   - 모델별 tar.gz 를 흘려 읽으며 (디스크에 압축 파일을 두지 않음) 고른 범주·이미지 번호만 저장
   - 범주 (사진 같은 장면 위주): R-CR, R-BR, C-MR, C-MI, R-RR (각 90 프롬프트)
     글자(C-TR)·논리 퍼즐 같은 범주는 뺌 → "글자 많으면 AI" 같은 지름길 방지
   - 프롬프트당 4장 중 --per-prompt 장 (기본 2, 같은 프롬프트 사진은 서로 비슷해서 다 쓰면 중복이 많음)
   - 파일 이름: <모델>/<범주>/<범주>-<프롬프트>-<번호>.png → group_id = corebench/<범주>-<프롬프트> (모델이 달라도 같은 프롬프트는 같은 세트)
2. Qwen-Image-Bench (Qwen, apache-2.0): 1,000 프롬프트 × 모델 18개 × 1장
   - 글자·디자인 프롬프트 제외 (dims_en 의 Text Rendering·Text Accuracy·Text Layout·Font·Graphic Design·Information Visualization·
     Art Design·Comic Creation·Storyboard Creation·Game Design·Product Design + 프롬프트의 poster·infographic·logo·chart 등)
   - group_id = qwenbench/<ID>
3. 결과: data/raw/extra_ai/<데이터셋>/<모델>/… + data/manifests/extra_ai_raw.csv (label=AI, split=X → 00_add_extra_ai.py 가 세트를 정함)
   끊겨도 다시 실행하면 끝난 모델·받은 파일은 건너뜀

OpenFake test 와 겹치는 생성기 (GPT-Image-1.5, gpt-image-2, Nano Banana Pro, Seedream 5.0, FLUX.2-klein-9B, Z-Image-Turbo) 도 받음 (exp020b = 서비스용)
   → OpenFake test 결과는 "겹치는 생성기 / 안 겹치는 생성기" 로 나눠서 보고 (run_exp018.py)

사용 예 (ml/ 폴더):
  python scripts/00_get_extra_ai.py                 # 기본 모델 전부
  python scripts/00_get_extra_ai.py --only qwen     # Qwen-Image-Bench 만
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABEL_AI, MANIFEST_FIELDS, ML_DIR, rel  # noqa: E402

COREB = "datasets/lioooox/T2I-CoReBench-Images"
QWEN_REPO = "Qwen/Qwen-Image-Bench"
QWEN_JSONL = "qwen_image_bench_hf_v0518.jsonl"
COREB_DIMS = ["R-CR", "R-BR", "C-MR", "C-MI", "R-RR"]
# 사진 같은 결과를 내는 최신·주요 모델 (약한 통합 모델 BAGEL·Janus 등은 뺌)
COREB_MODELS = [
    "GPT-4o", "GPT-Image-1.5", "Nano-Banana", "Nano-Banana-2", "Nano-Banana-Pro", "Gemini-2.0-Flash",
    "imagen-4", "imagen-4-ultra", "Seedream-3", "Seedream-4", "Seedream-4.5",
    "Qwen-Image", "Qwen-Image-2512", "HunyuanImage-3.0", "Z-Image", "Z-Image-Turbo", "LongCat-Image",
    "FLUX.2-dev", "FLUX.2-klein-9B", "FLUX.2-klein-4B", "FLUX.1-Krea-dev", "HiDream-I1", "SD-3.5-Large",
]
QWEN_SKIP_DIMS = ["Text Rendering", "Text Accuracy", "Text Layout", "Font", "Graphic Design", "Information Visualization",
                  "Art Design", "Comic Creation", "Storyboard Creation", "Game Design", "Product Design"]
QWEN_SKIP_WORDS = ["poster", "infographic", "typograph", "logo", "chart", "diagram", "slide", "menu", "banner", "comic",
                   "screenshot", "user interface", " ui ", "calligraph", "book cover", "magazine cover", "flyer", "brochure",
                   "wall chart", "table of", "sign that reads", "text that reads", "the words", "lettering", "storyboard"]
FIELDS = MANIFEST_FIELDS


# 모델 이름 통일 (소문자, 공백 → -)
def norm_gen(name: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")


# 받은 목록 읽기 {path: 줄}
def load_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["path"]: r for r in csv.DictReader(f)}


# 목록에 줄 이어 쓰기 (없으면 머리줄부터)
def append_rows(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


# CoReBench: 모델별 tar.gz 를 흘려 읽으며 고른 범주·장수만 저장
def get_corebench(fs, out: Path, manifest: Path, models: list[str], per_prompt: int) -> None:
    done_dir = out / "_done"
    done_dir.mkdir(parents=True, exist_ok=True)
    keep_idx = set(range(per_prompt))
    for mi, model in enumerate(models, 1):
        mark = done_dir / f"{model}.json"
        if mark.exists():
            print(f"[CoReBench {mi}/{len(models)}] {model}: 이미 끝남 ({json.loads(mark.read_text())['saved']}장)")
            continue
        src = f"{COREB}/{model}.tar.gz"
        try:
            size = fs.info(src)["size"]
        except FileNotFoundError:
            print(f"[CoReBench {mi}/{len(models)}] {model}: 데이터셋에 없음 → 건너뜀")
            continue
        print(f"[CoReBench {mi}/{len(models)}] {model}: {size / 1e9:.1f}GB 흘려 읽는 중 …", flush=True)
        t0, rows, seen = time.time(), [], 0
        gen = norm_gen(model)
        for attempt in range(3):
            try:
                rows, seen = [], 0
                with fs.open(src, "rb", block_size=1 << 23) as f, tarfile.open(fileobj=f, mode="r|gz") as tar:
                    for m in tar:
                        if not m.isfile():
                            continue
                        seen += 1
                        mm = re.search(r"([CR]-[A-Z]{2})-(\d+)-(\d+)\.\w+$", m.name)
                        if not mm or mm.group(1) not in COREB_DIMS or int(mm.group(3)) not in keep_idx:
                            continue
                        dst = out / model / mm.group(1) / Path(m.name).name
                        if not dst.exists():
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(tar.extractfile(m).read())
                        rows.append({"path": rel(dst), "label": LABEL_AI, "source": "corebench", "generator": gen,
                                     "group_id": f"corebench/{mm.group(1)}-{mm.group(2)}", "split": "X", "variant": "orig"})
                        if seen % 2000 == 0:
                            print(f"    {seen}개 읽음 · 저장 {len(rows)}장 · {time.time() - t0:.0f}초", flush=True)
                break
            except Exception as e:  # noqa: BLE001  (연결 끊김 → 처음부터 다시, 이미 저장한 파일은 그대로)
                print(f"    끊김 ({e}) → 다시 시도 {attempt + 1}/3", flush=True)
                time.sleep(10)
        else:
            print(f"    {model} 실패 → 나중에 다시 실행하면 이어서")
            continue
        have = load_manifest(manifest)
        append_rows(manifest, [r for r in rows if r["path"] not in have])
        mark.write_text(json.dumps({"saved": len(rows), "files_in_tar": seen}), encoding="utf-8")
        print(f"    {model}: {len(rows)}장 저장 (압축 안 {seen}개) · {time.time() - t0:.0f}초", flush=True)


# Qwen-Image-Bench: 글자·디자인 프롬프트를 뺀 사진만 받기 (여러 개 동시에)
def get_qwen(fs, out: Path, manifest: Path, workers: int) -> None:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(QWEN_REPO, QWEN_JSONL, repo_type="dataset")
    rows = [json.loads(x) for x in open(p, encoding="utf-8")]
    model_cols = [k for k in rows[0] if isinstance(rows[0][k], str) and rows[0][k].startswith("images/")]
    keep, why = [], {"글자·디자인 범주": 0, "글자·디자인 낱말": 0}
    for r in rows:
        dims = str(r.get("dims_en", ""))
        text = " " + str(r.get("prompt_en", "")).lower() + " "
        if any(d in dims for d in QWEN_SKIP_DIMS):
            why["글자·디자인 범주"] += 1
        elif any(w in text for w in QWEN_SKIP_WORDS):
            why["글자·디자인 낱말"] += 1
        else:
            keep.append(r)
    print(f"[Qwen-Image-Bench] 프롬프트 {len(rows)}개 → {len(keep)}개 사용 (제외 {why}) · 모델 {len(model_cols)}개")
    (out / "kept_prompts.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "kept_prompts.json").write_text(json.dumps([{"ID": r["ID"], "prompt_en": r["prompt_en"]} for r in keep],
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
    jobs = [(r, m) for r in keep for m in model_cols if r.get(m)]

    def fetch(job):
        r, m = job
        dst = out / r[m].removeprefix("images/")
        if not dst.exists():
            for attempt in range(3):
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with fs.open(f"datasets/{QWEN_REPO}/{r[m]}", "rb") as f:
                        data = f.read()
                    dst.write_bytes(data)
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(3 * (attempt + 1))
            else:
                return None
        return {"path": rel(dst), "label": LABEL_AI, "source": "qwenbench", "generator": norm_gen(m),
                "group_id": f"qwenbench/{r['ID']}", "split": "X", "variant": "orig"}

    have = load_manifest(manifest)
    new, fail = [], 0
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(fetch, jobs), 1):
            if res is None:
                fail += 1
            elif res["path"] not in have:
                new.append(res)
            if i % 500 == 0:
                print(f"    {i}/{len(jobs)} · 실패 {fail}", flush=True)
                append_rows(manifest, new)
                have.update({x["path"]: x for x in new})
                new = []
    append_rows(manifest, new)
    print(f"    Qwen-Image-Bench: {len(jobs) - fail}/{len(jobs)}장 · 실패 {fail} (다시 실행하면 실패한 것만 다시 받음)")


# 인자 읽기 → CoReBench·Qwen-Image-Bench 받기
def main() -> None:
    ap = argparse.ArgumentParser(description="CoReBench + Qwen-Image-Bench AI 이미지 받기 (exp020)")
    ap.add_argument("--out-root", default="data/raw/extra_ai")
    ap.add_argument("--manifest", default="data/manifests/extra_ai_raw.csv")
    ap.add_argument("--only", choices=["corebench", "qwen"], default=None)
    ap.add_argument("--models", default="", help="CoReBench 모델 (쉼표, 기본: 주요 23개)")
    ap.add_argument("--per-prompt", type=int, default=2, help="CoReBench 프롬프트당 저장할 장수 (0~4)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    out = ML_DIR / a.out_root
    manifest = ML_DIR / a.manifest
    if a.only in (None, "qwen"):
        get_qwen(fs, out / "qwenbench", manifest, a.workers)
    if a.only in (None, "corebench"):
        models = [m.strip() for m in a.models.split(",") if m.strip()] or COREB_MODELS
        get_corebench(fs, out / "corebench", manifest, models, a.per_prompt)
    rows = load_manifest(manifest)
    from collections import Counter

    c = Counter((r["source"], r["generator"]) for r in rows.values())
    print(f"\n{rel(manifest)}: {len(rows)}장")
    for (s, g), n in sorted(c.items()):
        print(f"  {s:10s} {g:28s} {n}")


if __name__ == "__main__":
    main()
