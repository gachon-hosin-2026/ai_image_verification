# 서비스 경로 그대로 시험하기 (외부 시험 세트 · 실환경 테스트셋)
# 1. 이미지 파일 바이트 → backend Stage 0(preprocess_bytes) → Stage 3(run_model, 짧은 변 288 → 256 → 224) → detector.onnx
#    → 서버가 실제로 내는 실사 확률과 같은 값. 학습 코드(ml)와 서버 전처리가 어긋나는 문제도 같이 드러남
# 2. 변형(--variants)은 파일 바이트에 바로 적용해서 서버에 넣음
#    - orig : 받은 파일 그대로
#    - jpeg75 : 같은 크기로 JPEG 품질 75 재압축
#    - sns  : 50% 축소 + JPEG 75 (backend simulate_sns_recompression, 서버 재압축 테스트와 같음)
#    실환경 테스트셋은 진짜 카톡·캡처 파일이 있으므로 orig 만 쓰면 됨 (variant 칸이 manifest 에 이미 있음)
# 3. 결과
#    - artifacts/eval/<name>/preds.csv : 이미지마다 실사 확률 (끊겨도 이어서 계산)
#    - experiments/eval/<name>.csv     : 묶음별 요약 (커밋) → 생성기별 AI 잡은 비율, 실사 출처별 맞힌 비율, AUC
# 4. ⚠️ 시험 전용. 이 결과를 보고 기준값·학습을 바꿨다면 그 뒤 수치에는 "튜닝 후" 표시
#
# manifest 대신 실환경 테스트셋 폴더(docs/test-set-guide.md 구조)를 바로 줄 수 있음:
#   testset/own/real/<영문이름>/*, testset/own/ai/<생성기>/*,
#   testset/own_routes/{kakao,capture}/{real/<영문이름>, ai/<생성기>}/*
#
# 사용 예 (ml/ 폴더, backend 패키지 필요: pip install -r ../backend/requirements.txt):
#   python scripts/eval_service.py --manifest data/manifests/openfake_core.csv \
#     --onnx artifacts/exp013_ensemble/detector.onnx --name openfake_core_exp013 --variants orig,jpeg75,sns
#   python scripts/eval_service.py --fieldtest-dir data/raw/testset --onnx ... --name fieldtest_exp013
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(ML_DIR.parent / "backend"))

from common import LABEL_AI, LABEL_REAL, read_manifest, rel, resolve  # noqa: E402

try:
    from app.pipeline import stage3_model  # noqa: E402
    from app.pipeline.stage0_preprocess import preprocess_bytes, simulate_sns_recompression  # noqa: E402
except ImportError as e:
    sys.exit(f"backend 패키지를 불러오지 못함: {e}\n→ pip install -r ../backend/requirements.txt")

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VARIANTS = {
    "orig": lambda raw: raw,
    "jpeg75": lambda raw: simulate_sns_recompression(raw, scale=1.0, quality=75),
    "sns": lambda raw: simulate_sns_recompression(raw, scale=0.5, quality=75),
}
PRED_FIELDS = ["path", "variant", "label", "generator", "source", "p_real"]
SUMMARY_FIELDS = ["name", "onnx", "variant", "kind", "group", "n", "correct", "mean_p_real", "auc_vs_real"]


# 실환경 테스트셋 폴더 → manifest 줄
# 1. 경로(variant) = own → orig, own_routes/<경로> → <경로>
# 2. 실사: generator = 기기 (파일 이름 <이름>_<기기>_<번호> 의 가운데), source = own-<이름>
#    AI  : generator = 생성기 폴더 이름, source = own-ai
# 3. group_id = 파일 이름(확장자 제외) → 같은 사진의 원본·카톡·캡처가 같은 묶음
def fieldtest_rows(root: Path) -> list[dict[str, str]]:
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        parts = p.relative_to(root).parts
        if parts[0] == "own" and len(parts) >= 4:
            variant, kind, who = "orig", parts[1], parts[2]
        elif parts[0] == "own_routes" and len(parts) >= 5:
            variant, kind, who = parts[1], parts[2], parts[3]
        else:
            continue
        if kind not in ("real", "ai"):
            continue
        tokens = p.stem.split("_")
        if kind == "real":
            gen, label, source = (tokens[1] if len(tokens) >= 3 else "unknown"), LABEL_REAL, f"own-{who}"
        else:
            gen, label, source = who, LABEL_AI, "own-ai"
        rows.append({"path": str(p), "label": str(label), "generator": gen, "source": source,
                     "group_id": p.stem, "split": "X", "variant": variant})
    return rows


# AUC 계산 (순위 합 방식)
def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    # 실사(pos)의 실사 확률이 AI(neg) 보다 높을 확률 (동점 0.5)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(allv):  # 동점은 평균 순위
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# 변형·생성기별 정답률·AUC 요약
def summarize(preds: list[dict], name: str, onnx: str) -> list[dict]:
    out = []
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in preds:
        by_variant[r["variant"]].append(r)
    for v, rs in sorted(by_variant.items()):
        real = np.array([float(r["p_real"]) for r in rs if int(r["label"]) == LABEL_REAL])
        ai = np.array([float(r["p_real"]) for r in rs if int(r["label"]) == LABEL_AI])
        # 전체
        if len(real) and len(ai):
            out.append({"kind": "all", "group": "전체", "variant": v, "n": len(rs),
                        "correct": ((real >= 0.5).sum() + (ai < 0.5).sum()) / len(rs),
                        "mean_p_real": float(np.mean([float(r["p_real"]) for r in rs])), "auc_vs_real": auc(real, ai)})
        # 실사 출처별: 맞힌 비율 = 실사로 본 비율 (1 - 실사 오탐)
        groups: dict[tuple[str, str], list[float]] = defaultdict(list)
        for r in rs:
            kind = "real" if int(r["label"]) == LABEL_REAL else "ai"
            groups[(kind, r["generator"] if kind == "ai" else (r["source"] + ":" + r["generator"]))].append(float(r["p_real"]))
        for (kind, g), ps in sorted(groups.items()):
            ps = np.array(ps)
            correct = (ps >= 0.5).mean() if kind == "real" else (ps < 0.5).mean()
            out.append({"kind": kind, "group": g, "variant": v, "n": len(ps), "correct": float(correct),
                        "mean_p_real": float(ps.mean()), "auc_vs_real": auc(real, ps) if kind == "ai" else float("nan")})
    for r in out:
        r.update({"name": name, "onnx": onnx})
        for k in ("correct", "mean_p_real", "auc_vs_real"):
            r[k] = "" if r[k] != r[k] else round(float(r[k]), 4)  # NaN → 빈칸
    return out


# 이미지마다 서버와 같은 전처리로 실사 확률 계산 → 결과·요약 저장
def main() -> None:
    ap = argparse.ArgumentParser(description="서비스 경로(backend Stage 0·3 + detector.onnx) 그대로 시험")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", nargs="+", help="manifest CSV (여러 개 가능)")
    src.add_argument("--fieldtest-dir", help="실환경 테스트셋 폴더 (testset/)")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--name", required=True, help="결과 이름 (artifacts/eval/<name>/, experiments/eval/<name>.csv)")
    ap.add_argument("--variants", default="orig", help=f"쉼표로 구분 {list(VARIANTS)}")
    ap.add_argument("--limit", type=int, default=0, help="생성기·출처마다 최대 장수 (0 = 전부, 연습용)")
    args = ap.parse_args()

    variants = [v for v in args.variants.split(",") if v]
    if bad := set(variants) - set(VARIANTS):
        sys.exit(f"모르는 변형: {bad}")

    if args.fieldtest_dir:
        rows = fieldtest_rows(resolve(args.fieldtest_dir))
        variants = ["orig"]  # 실제 경로 파일이 이미 있음
    else:
        rows = [r for m in args.manifest for r in read_manifest(resolve(m))]
    if args.limit:
        seen: dict[tuple, int] = defaultdict(int)
        kept = []
        for r in rows:
            k = (r["label"], r["generator"], r["source"], r.get("variant", "orig"))
            if seen[k] < args.limit:
                seen[k] += 1
                kept.append(r)
        rows = kept
    if not rows:
        sys.exit("시험할 이미지가 없음")

    out_dir = ML_DIR / "artifacts" / "eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "preds.csv"
    done = set()
    if pred_path.exists():
        with open(pred_path, newline="", encoding="utf-8") as f:
            done = {(r["path"], r["variant"]) for r in csv.DictReader(f)}

    # 실환경 테스트셋은 경로 이름이 variant, 외부 세트는 --variants 로 만든 변형이 variant
    jobs = []
    for r in rows:
        for v in variants:
            tag = r.get("variant", "orig") if args.fieldtest_dir else v
            if (r["path"], tag) not in done:
                jobs.append((r, v, tag))
    print(f"이미지 {len(rows)}장 × 변형 {variants} → 남은 계산 {len(jobs)}건")

    session = stage3_model.load_model(resolve(args.onnx))
    failed = 0
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td, open(pred_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PRED_FIELDS)
        if not done:
            w.writeheader()
        for i, (r, v, tag) in enumerate(jobs, 1):
            try:
                raw = VARIANTS[v](resolve(r["path"]).read_bytes())
                pre = preprocess_bytes(raw)
                p = stage3_model.run_model(session, pre.model_tensor, pre.original_rgb, Path(td) / "h.png").dl_human_prob
            except Exception:  # 서버도 거절하는 파일 (형식 오류·깨짐)
                failed += 1
                continue
            w.writerow({"path": r["path"], "variant": tag, "label": r["label"], "generator": r["generator"],
                        "source": r["source"], "p_real": p})
            if i % 100 == 0 or i == len(jobs):
                f.flush()
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(jobs)} ({rate:.1f}건/초, 남은 시간 약 {(len(jobs) - i) / rate / 60:.0f}분)")
    if failed:
        print(f"실패(건너뜀): {failed}건")

    with open(pred_path, newline="", encoding="utf-8") as f:
        preds = list(csv.DictReader(f))
    summary = summarize(preds, args.name, Path(args.onnx).parent.name + "/" + Path(args.onnx).name)
    sum_path = ML_DIR / "experiments" / "eval" / f"{args.name}.csv"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sum_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summary)

    print(f"\n{'변형':<8}{'종류':<6}{'묶음':<34}{'장수':>6}{'맞힌 비율':>10}{'평균 실사확률':>13}{'AUC':>8}")
    for r in summary:
        print(f"{r['variant']:<8}{r['kind']:<6}{r['group'][:33]:<34}{r['n']:>6}{r['correct']:>10}{r['mean_p_real']:>13}"
              f"{r['auc_vs_real']:>8}")
    print(f"\n요약: {rel(sum_path)}  (맞힌 비율: 실사 = 실사로 본 비율, AI = AI 로 잡은 비율, 기준 0.5)")


if __name__ == "__main__":
    main()
