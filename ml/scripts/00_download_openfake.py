# 0단계 — OpenFake 시험용 일부만 내려받기 (Hugging Face: ComplexDataLab/OpenFake, CC BY-NC 4.0)
# 최신 생성기(GPT Image 1.5·2, Nano Banana Pro, Midjourney 7, Flux 2, Seedream 등)에서 우리 모델이 얼마나 맞히는지 보는 "시험 전용" 데이터
# 학습·메타 분류기·기준값 조정에 쓰지 않음 (manifest 의 split 을 X = 외부 시험 으로 둠)
#
# 받는 방식 (전체 수 TB 를 받지 않음)
# 1. 시험 세트는 5GB 파일 여러 개이고, 각 파일은 148장 단위 묶음(row group)으로 나뉘며 생성기가 무작위로 섞여 있음
# 2. 먼저 모든 묶음의 "생성기 이름 칸" 만 읽어 목록을 만듦 (이미지는 안 받음, 몇 분) → data/raw/openfake/index_*.json 에 저장
# 3. 생성기마다 목표 장수(--per-model)를 채우는 데 가장 도움이 되는 묶음부터 고름 (드문 생성기에 가중치), 총 용량(--max-gb) 까지만
# 4. 고른 묶음만 받아 이미지를 '원래 파일 바이트 그대로' 저장 (JPEG·PNG 압축 정보 보존)
# 5. 중간에 끊겨도 다시 실행하면 이어서 받음 (받은 묶음은 state 파일에 기록)
# 6. manifest 에 적혀 있는데 파일이 없는 사진(git pull 로 manifest 만 받은 경우)은 먼저 그 사진들만 다시 받음
#    → 팀원 모두 같은 시험 사진을 갖게 됨. manifest 에 이미 있는 사진은 줄을 다시 쓰지 않음 (중복 줄 방지)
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
from common import LABEL_AI, LABEL_REAL, MANIFEST_FIELDS, ML_DIR, rel, resolve  # noqa: E402

REPO = "datasets/ComplexDataLab/OpenFake"
SPLIT_EXTERNAL = "X"  # 외부 시험 세트 (A/B/C/D 와 섞이지 않게)
INDEX_COLS = ["model", "label", "row_id"]
SAVE_COLS = ["image", "model", "label", "type", "row_id"]


# 파일 앞부분으로 확장자 추측
def guess_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


# 파일 이름에 쓸 수 없는 글자 제거
def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80] or "x"


# 생성기·라벨별 개수를 세는 키
def key(model: str, label: str) -> str:
    return f"{label}|{model}"


# 1단계: 묶음별 생성기 장수 + row_id 목록 (이미지 칸은 읽지 않음)
# 1. need_row_ids=True 인데 예전 목록(row_id 없음)이면 다시 만듦 → manifest 의 사진이 어느 묶음에 있는지 찾는 데 씀
# 2. index_files>0 이면 파일을 골고루 그만큼만 읽음 (train 은 파일 수백 개·수 TB 라 전부 읽으면 몇 시간)
def build_index(fs, config: str, split: str, path: Path, need_row_ids: bool = False, index_files: int = 0) -> list[dict]:
    if path.exists():
        index = json.loads(path.read_text(encoding="utf-8"))
        if not need_row_ids or all("row_ids" in g for g in index):
            return index
        print("목록에 row_id 가 없어 다시 만듦 (manifest 사진 복원용)")
    import pyarrow.parquet as pq

    files = sorted(p for p in fs.ls(f"{REPO}/{config}", detail=False) if Path(p).name.startswith(f"{split}-"))
    if index_files and len(files) > index_files:
        step = len(files) / index_files
        print(f"파일 {len(files)}개 중 골고루 {index_files}개만 목록으로 만듦", flush=True)
        files = [files[int(i * step)] for i in range(index_files)]
    index = []
    for n, p in enumerate(files, 1):
        with fs.open(p, "rb", block_size=1 << 20) as f:
            pf = pq.ParquetFile(f)
            for i in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(i, columns=INDEX_COLS)
                counts = Counter(key(m, l) for m, l in zip(t.column("model").to_pylist(), t.column("label").to_pylist()))
                index.append({"file": p, "rg": i, "bytes": pf.metadata.row_group(i).total_byte_size, "counts": dict(counts),
                              "row_ids": t.column("row_id").to_pylist()})
        print(f"  목록 {n}/{len(files)}: {Path(p).name}", flush=True)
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


# manifest 읽기 → {path: 줄}
# 1. 같은 path 가 여러 번 있으면(예전 버그로 생긴 중복 줄) 하나만 남기고 파일을 다시 씀
def read_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    listed = {r["path"]: r for r in rows}
    if len(listed) < len(rows):
        print(f"manifest 중복 줄 {len(rows) - len(listed)}개 정리: {rel(path)}")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            w.writeheader()
            w.writerows({k: r.get(k, "") for k in MANIFEST_FIELDS} for r in listed.values())
    return listed


# 생성기별 목표 장수를 채우는 묶음만 골라 받아 저장 + manifest 작성
# 1. 이미 받은 파일·줄은 건너뜀 → 중간에 끊겨도 다시 실행하면 이어서 받음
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
    ap.add_argument("--index-files", type=int, default=0, help="목록을 만들 파일 수 (0 = 전부, train 처럼 큰 분할용)")
    args = ap.parse_args()

    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    root = resolve(args.out_root)
    manifest = resolve(args.manifest or f"data/manifests/openfake_{args.config}.csv")
    listed = read_manifest(manifest)
    missing = {r["group_id"].split("/", 1)[1]: r for r in listed.values() if not (ML_DIR / r["path"]).exists()}

    index = build_index(fs, args.config, args.split, root / f"index_{args.config}_{args.split}.json",
                        need_row_ids=bool(missing), index_files=args.index_files)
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

    def mark_done(g: dict) -> None:
        done.add(f"{g['file']}#{g['rg']}")
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(sorted(done)), encoding="utf-8")

    def read_group(g: dict) -> list[dict]:
        with fs.open(g["file"], "rb", block_size=1 << 22) as f:
            return pq.ParquetFile(f).read_row_group(g["rg"], columns=SAVE_COLS).to_pylist()

    # 1) manifest 에 있는데 파일이 없는 사진 복원 (그 사진이 든 묶음만 받음, manifest 는 그대로)
    if missing:
        groups = [g for g in index if missing.keys() & set(g.get("row_ids", []))]
        print(f"\nmanifest 에 있는데 파일이 없는 사진 {len(missing)}장 → 묶음 {len(groups)}개에서 복원")
        restored = 0
        for n, g in enumerate(groups, 1):
            for row in read_group(g):
                r = missing.pop(row["row_id"], None)
                data = (row["image"] or {}).get("bytes")
                if r is None or not data:
                    continue
                dst = ML_DIR / r["path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                restored += 1
            mark_done(g)
            print(f"  {n}/{len(groups)} 묶음 완료 · 복원 {restored}장")
        if missing:
            print(f"  찾지 못한 사진 {len(missing)}장 (데이터셋이 바뀌었을 수 있음): {list(missing)[:3]}")

    # 2) 목표 장수까지 새로 받기 (manifest 에 이미 있는 사진은 장수로 세고 줄은 다시 쓰지 않음)
    saved = Counter(key(r["generator"], "real" if r["label"] == str(LABEL_REAL) else "fake") for r in listed.values())
    # 목표에서 이미 저장한 장수를 빼고 고름 (목록을 다른 파일 묶음으로 다시 만들어도 이어 받기가 정확함)
    need_left = {k: max(0, v - saved[k]) for k, v in need.items()}
    left_index = [g for g in index if f"{g['file']}#{g['rg']}" not in done]
    print("모자란 장수: " + ", ".join(f"{k.split('|', 1)[1]} {v}" for k, v in sorted(need_left.items(), key=lambda x: -x[1]) if v > 0)[:600])
    picked = choose(left_index, need_left, int(args.max_gb * 1e9), set())
    print(f"\n받을 묶음 {len(picked)}개, 약 {sum(g['bytes'] for g in picked) / 1e9:.1f}GB (이미 받은 묶음 {len(done)}개)")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    new_file = not manifest.exists()
    with open(manifest, "a", newline="", encoding="utf-8") as mf:
        w = csv.DictWriter(mf, fieldnames=MANIFEST_FIELDS)
        if new_file:
            w.writeheader()
        for n, g in enumerate(picked, 1):
            for row in read_group(g):
                k = key(row["model"], row["label"])
                if k not in need or saved[k] >= need[k]:
                    continue
                data = (row["image"] or {}).get("bytes")
                if not data:
                    continue
                folder = root / args.config / args.split / row["label"] / safe(row["model"])
                dst = folder / f"{safe(row['row_id'])}{guess_ext(data)}"
                if rel(dst) in listed:
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)  # 원본 바이트 그대로
                saved[k] += 1
                r = {
                    "path": rel(dst), "label": LABEL_REAL if row["label"] == "real" else LABEL_AI,
                    "source": f"openfake-{args.config}-{row.get('type') or ''}", "generator": row["model"],
                    "group_id": f"openfake/{row['row_id']}", "split": SPLIT_EXTERNAL, "variant": "orig",
                }
                listed[r["path"]] = r
                w.writerow(r)
            mf.flush()
            mark_done(g)
            print(f"  {n}/{len(picked)} 묶음 완료 · 저장 {sum(saved.values())}장")

    print("\n생성기별 저장 장수 (목표 대비)")
    for k in sorted(need, key=lambda k: (not k.startswith("real|"), k)):
        print(f"  {k:<40}{saved[k]:>5} / {need[k]}")
    print(f"manifest: {rel(manifest)}")


if __name__ == "__main__":
    main()
