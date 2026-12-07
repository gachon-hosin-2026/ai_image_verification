# 1단계 — 이미지 목록(manifest) 만들기 + 세트 나누기
# 1. 폴더를 훑어서 이미지 파일마다 한 줄씩 CSV 로 기록 (경로, 라벨, 생성기, 세트)
# 2. --real / --ai 폴더는 A/B/C 로 나누고, --unseen 폴더는 전부 D(학습에 안 쓴 생성기)로 넣음
# 3. 이미지 자체는 복사하지 않음. 그래서 이 CSV 만 Git 에 올려서 팀원끼리 같은 세트를 공유할 수 있음
#
# 사용 예:
#   python scripts/01_build_manifest.py --real data/raw/real \
#     --ai data/raw/ai/sd14:sd14 --unseen data/raw/unseen/dalle3:dalle3 --out data/manifests/base.csv
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABEL_AI, LABEL_REAL, SPLIT_UNSEEN, assign_split, rel, resolve, write_manifest  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# 폴더 안 이미지 파일 목록 (하위 폴더 포함)
def scan(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


# "경로:생성기이름" 형식을 나눔. 생성기 이름이 없으면 폴더 이름 사용
def parse_spec(spec: str) -> tuple[Path, str]:
    if ":" in spec and not (len(spec) > 1 and spec[1] == ":" and spec.count(":") == 1):  # Windows C:\ 대비
        path, gen = spec.rsplit(":", 1)
    else:
        path, gen = spec, Path(spec).name
    return resolve(path), gen


# 실사·AI·처음 보는 생성기 폴더 → manifest CSV
def main() -> None:
    ap = argparse.ArgumentParser(description="이미지 목록 만들기 + 세트 분리")
    ap.add_argument("--real", action="append", default=[], help="실사 이미지 폴더 (여러 번 가능). '경로:출처이름' 가능")
    ap.add_argument("--ai", action="append", default=[], help="AI 이미지 폴더 '경로:생성기이름' (여러 번 가능)")
    ap.add_argument("--unseen", action="append", default=[], help="학습에 안 쓸 생성기 폴더 '경로:생성기이름' → 세트 D")
    ap.add_argument("--out", default="data/manifests/base.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = []

    def add(folder: Path, label: int, generator: str, unseen: bool) -> None:
        files = scan(folder)
        if not files:
            print(f"⚠️ 이미지가 없습니다: {folder}")
        for p in files:
            # group_id: 출처 + 파일 이름. 나중에 변형본도 이 값을 그대로 물려받음
            group_id = f"{generator}/{p.relative_to(folder).with_suffix('').as_posix()}"
            rows.append({
                "path": rel(p),
                "label": label,
                "source": folder.name,
                "generator": generator,
                "group_id": group_id,
                "split": SPLIT_UNSEEN if unseen else assign_split(group_id, seed=args.seed),
                "variant": "orig",
            })

    for spec in args.real:
        folder, name = parse_spec(spec)
        add(folder, LABEL_REAL, f"real-{name}", unseen=False)
    for spec in args.ai:
        folder, gen = parse_spec(spec)
        add(folder, LABEL_AI, gen, unseen=False)
    for spec in args.unseen:
        folder, gen = parse_spec(spec)
        add(folder, LABEL_AI, gen, unseen=True)

    if not rows:
        sys.exit("이미지를 하나도 찾지 못했습니다. 경로를 확인하세요.")

    write_manifest(rows, resolve(args.out))

    # 세트·라벨별 개수 출력 (실사/AI 균형 확인용)
    count = Counter((r["split"], "real" if r["label"] == LABEL_REAL else "ai") for r in rows)
    print(f"✅ {len(rows)}장 → {args.out}")
    for split in "ABCD":
        print(f"  세트 {split}: 실사 {count[(split, 'real')]:>6}  AI {count[(split, 'ai')]:>6}")


if __name__ == "__main__":
    main()
