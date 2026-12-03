# 0단계 — OpenFake 시험용 일부만 내려받기 (Hugging Face: ComplexDataLab/OpenFake, CC BY-NC 4.0)
# 최신 생성기(GPT Image 1.5·2, Nano Banana Pro, Midjourney 7, Flux 2, Seedream 등)에서 우리 모델이 얼마나 맞히는지 보는 "시험 전용" 데이터
# ⚠️ 학습·메타 분류기·기준값 조정에 쓰지 않음 (manifest 의 split 을 X = 외부 시험 으로 둠)
#
# 받는 방식 (전체 수 TB 를 받지 않음)
# 1. 시험 세트는 5GB 파일 여러 개이고, 각 파일은 148장 단위 묶음(row group)으로 나뉘며 생성기가 무작위로 섞여 있음
# 2. 먼저 모든 묶음의 "생성기 이름 칸" 만 읽어 목록을 만듦 (이미지는 안 받음, 몇 분) → data/raw/openfake/index_*.json 에 저장
# 3. 생성기마다 목표 장수(--per-model)를 채우는 데 가장 도움이 되는 묶음부터 고름 (드문 생성기에 가중치), 총 용량(--max-gb) 까지만
# 4. 고른 묶음만 받아 이미지를 '원래 파일 바이트 그대로' 저장 (JPEG·PNG 압축 정보 보존)
# 5. 중간에 끊겨도 다시 실행하면 이어서 받음 (받은 묶음은 state 파일에 기록)
#
# 설정
# - core/test: 실사 = ImageNet·DOCCI, AI = 최신 생성기 20여 종 (대부분 원본 PNG/JPEG)
# - reddit/test: Reddit 에서 모은 실사·AI (모두 인터넷 JPEG) → 실제로 퍼진 이미지 시험
#
# 사용 예 (ml/ 폴더):
#   python scripts/00_download_openfake.py --config core --per-model 300 --per-real 600 --max-gb 12
#   python scripts/00_download_openfake.py --config reddit --per-model 600 --per-real 600 --max-gb 4
#   python scripts/00_download_openfake.py --config core --index-only     # 목록만 만들고 생성기별 장수 보기
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABEL_AI, LABEL_REAL, MANIFEST_FIELDS, rel, resolve  # noqa: E402

REPO = "datasets/ComplexDataLab/OpenFake"
SPLIT_EXTERNAL = "X"  # 외부 시험 세트 (A/B/C/D 와 섞이지 않게)
INDEX_COLS = ["model", "label"]
SAVE_COLS = ["image", "model", "label", "type", "row_id"]


def guess_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80] or "x"


def key(model: str, label: str) -> str:
    return f"{label}|{model}"


# 1단계: 묶음별 생성기 장수 목록 (이미지 칸은 읽지 않음)
def build_index(fs, config: str, split: str, path: Path) -> list[dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    import pyarrow.parquet as pq

    files = sorted(p for p in fs.ls(f"{REPO}/{config}", detail=False) if Path(p).name.startswith(f"{split}-"))
    index = []
    for n, p in enumerate(files, 1):
        with fs.open(p, "rb", block_size=1 << 20) as f:
            pf = pq.ParquetFile(f)
            for i in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(i, columns=INDEX_COLS)
                counts = Counter(key(m, l) for m, l in zip(t.column("model").to_pylist(), t.column("label").to_pylist()))
                index.append({"file": p, "rg": i, "bytes": pf.metadata.row_group(i).total_byte_size, "counts": dict(counts)})
        print(f"  목록 {n}/{len(files)}: {Path(p).name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index), encoding="utf-8")
    return index


# 2단계: 목표 장수를 채우는 묶음 고르기 (욕심쟁이 방식)
# 1. 남은 목표 기준으로 "이 묶음이 채워 주는 장수 × 드문 정도(1/전체 장수)" 가 큰 묶음부터
# 2. 다 채우거나 용량을 넘으면 멈춤
def choose(index: list[dict], need: dict[str, int], max_bytes: int, done: set[str]) -> list[dict]:
    total = Counter()
    for g in index:
        total.update(g["counts"])
    weight = {k: 1.0 / max(1, total[k]) for k in need}
    need = dict(need)
    for g in index:  # 이미 받은 묶음만큼 목표에서 뺌
        if f"{g['file']}#{g['rg']}" in done:
            for k, c in g["counts"].items():
                if k in need:
                    need[k] = max(0, need[k] - c)
    left = [g for g in index if f"{g['file']}#{g['rg']}" not in done]
    picked, used = [], 0
    while any(v > 0 for v in need.values()) and left:
        best = max(left, key=lambda g: sum(min(need.get(k, 0), c) * weight.get(k, 0) for k, c in g["counts"].items()))
        gain = sum(min(need.get(k, 0), c) for k, c in best["counts"].items())
        if gain == 0 or used + best["bytes"] > max_bytes:
            break
        picked.append(best)
        used += best["bytes"]
        left.remove(best)
        for k, c in best["counts"].items():
            if k in need:
                need[k] = max(0, need[k] - c)
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenFake 시험용 일부 내려받기 (원본 바이트 그대로)")
    ap.add_argument("--config", default="core", choices=["core", "reddit"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-model", type=int, default=300, help="AI 생성기마다 최대 장수")
    ap.add_argument("--per-real", type=int, default=600, help="실사 출처(imagenet, docci, reddit)마다 최대 장수")
    ap.add_argument("--models", default="", help="받을 생성기 (쉼표, 비우면 전부)")
    ap.add_argument("--max-gb", type=float, default=12.0, help="받을 최대 용량 (묶음 크기 기준)")
    ap.add_argument("--out-root", default="data/raw/openfake")
    ap.add_argument("--manifest", default="", help="기본: data/manifests/openfake_<config>.csv")
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    root = resolve(args.out_root)
    index = build_index(fs, args.config, args.split, root / f"index_{args.config}_{args.split}.json")
    total = Counter()
    for g in index:
        total.update(g["counts"])
    print(f"\n{args.config}/{args.split}: 묶음 {len(index)}개, 생성기별 전체 장수")
    for k, c in sorted(total.items(), key=lambda x: -x[1]):
        print(f"  {k:<40}{c:>7}")
    if args.index_only:
        return

    wanted = set(filter(None, args.models.split(",")))
    need = {k: (args.per_real if k.startswith("real|") else args.per_model)
            for k in total if k.startswith("real|") or not wanted or k.split("|", 1)[1] in wanted}

    state_path = root / f"state_{args.config}_{args.split}.json"
    done: set[str] = set(json.loads(state_path.read_text(encoding="utf-8"))) if state_path.exists() else set()
    manifest = resolve(args.manifest or f"data/manifests/openfake_{args.config}.csv")
    saved = Counter()
    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                saved[key(r["generator"], "real" if r["label"] == str(LABEL_REAL) else "fake")] += 1

    picked = choose(index, need, int(args.max_gb * 1e9), done)
    print(f"\n받을 묶음 {len(picked)}개, 약 {sum(g['bytes'] for g in picked) / 1e9:.1f}GB (이미 받은 묶음 {len(done)}개)")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    new_file = not manifest.exists()
    with open(manifest, "a", newline="", encoding="utf-8") as mf:
        w = csv.DictWriter(mf, fieldnames=MANIFEST_FIELDS)
        if new_file:
            w.writeheader()
        for n, g in enumerate(picked, 1):
            with fs.open(g["file"], "rb", block_size=1 << 22) as f:
                t = pq.ParquetFile(f).read_row_group(g["rg"], columns=SAVE_COLS).to_pylist()
            for row in t:
                k = key(row["model"], row["label"])
                if k not in need or saved[k] >= need[k]:
                    continue
                data = (row["image"] or {}).get("bytes")
                if not data:
                    continue
                folder = root / args.config / args.split / row["label"] / safe(row["model"])
                folder.mkdir(parents=True, exist_ok=True)
                dst = folder / f"{safe(row['row_id'])}{guess_ext(data)}"
                dst.write_bytes(data)  # 원본 바이트 그대로
                saved[k] += 1
                w.writerow({
                    "path": rel(dst), "label": LABEL_REAL if row["label"] == "real" else LABEL_AI,
                    "source": f"openfake-{args.config}-{row.get('type') or ''}", "generator": row["model"],
                    "group_id": f"openfake/{row['row_id']}", "split": SPLIT_EXTERNAL, "variant": "orig",
                })
            mf.flush()
            done.add(f"{g['file']}#{g['rg']}")
            state_path.write_text(json.dumps(sorted(done)), encoding="utf-8")
            print(f"  {n}/{len(picked)} 묶음 완료 · 저장 {sum(saved.values())}장")

    print("\n생성기별 저장 장수 (목표 대비)")
    for k in sorted(need, key=lambda k: (not k.startswith("real|"), k)):
        print(f"  {k:<40}{saved[k]:>5} / {need[k]}")
    print(f"manifest: {rel(manifest)}")


if __name__ == "__main__":
    main()
