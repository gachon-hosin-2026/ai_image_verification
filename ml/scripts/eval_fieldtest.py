# 실환경 테스트셋 평가 — 실제 서비스와 같은 Stage 0~5 로 "최종 점수" 를 잼
# 1. eval_service.py 는 딥러닝 확률(Stage 3)만 잼. 여기서는 서버 실제 모드 그대로(orchestrator._run_production)
#    → 최종 점수·등급·조작 범위 + EXIF·C2PA 가감점까지 (카톡으로 메타데이터가 지워질 때의 차이를 볼 수 있음)
# 2. 폴더 구조: <root>/<경로->라벨>/파일
#    - 라벨 폴더 = real / ai, 앞에 "kakao-"·"capture-" 같은 경로가 붙으면 그 경로 (없으면 orig)
#      예: real/, ai/, kakao-real/, kakao-ai/, capture-real/
#    - 카톡 파일은 이름이 바뀌므로 같은 라벨의 원본과 "그림 내용" 으로 짝을 지음 (작은 흑백 썸네일 거리, 가로세로 비율)
# 3. 출처(source): 실사 = EXIF 기기 이름, AI = C2PA 발급자·파일 이름(gpt·gemini) → 모르면 unknown. 카톡 파일은 짝 원본의 출처, 짝이 없으면 no_original
#    → 메타데이터가 없어 못 알아보는 파일은 --source "1796*=gemini" 처럼 파일 이름 패턴으로 직접 지정 (원본에만 적용, 여러 번 가능)
# 4. HEIC 는 서버가 받지 않으므로 JPEG(품질 95, EXIF 유지)로 바꿔서 넣고 heic 칸에 표시
# 5. 서버가 거부하는 파일(형식 오류 등)은 멈추지 않고 status=rejected 로 기록 → 요약의 rejected 칸 (비율 계산에서는 뺌)
# 6. 결과
#    - artifacts/eval/<name>/preds.csv : 파일마다 점수 (파일 이름 포함 → 커밋 안 함)
#    - experiments/eval/<name>.csv     : 경로·라벨·출처별 요약 (파일 이름 없음 → 커밋)
#    - AI 판정 = 최종 점수 55 미만 (등급 "경고"·"위험"), 딥러닝만 = 실사 확률 0.5 미만
# 7. 시험 전용. 결과를 보고 기준값·학습을 바꿨다면 그 뒤 수치에는 "튜닝 후" 표시
#
# 사용 예 (ml/ 폴더, backend 패키지 + pillow-heif):
#   python scripts/eval_fieldtest.py --dir ../../realtest --name fieldtest_v1 --source "1796*=gemini"
from __future__ import annotations

import argparse
import csv
import fnmatch
import io
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(ML_DIR / "scripts"))
sys.path.insert(0, str(ML_DIR.parent / "backend"))

from common import rel, resolve  # noqa: E402
from eval_service import auc  # noqa: E402

try:
    from app.core.config import MODELS_DIR, Settings  # noqa: E402
    from app.core.errors import AppError  # noqa: E402
    from app.pipeline import orchestrator, stage3_model, stage4_ensemble  # noqa: E402
    from app.pipeline.orchestrator import ArtifactPaths, LoadedModels  # noqa: E402
    from app.pipeline.stage0_preprocess import preprocess_bytes  # noqa: E402
    from app.pipeline.stage1_metadata import analyze_metadata  # noqa: E402
except ImportError as e:
    sys.exit(f"backend 패키지를 불러오지 못함: {e}\n→ pip install -r ../backend/requirements.txt")

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

Image.MAX_IMAGE_PIXELS = None
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
AI_VERDICT_MAX = 55   # 이 점수 미만이면 AI 판정 (등급 경계: 경고 30~54, 위험 0~29)
PAIR_MAX_DIST = 0.08  # 썸네일 평균 차이(0~1)가 이보다 크면 짝 없음
PRED_FIELDS = ["path", "label", "route", "source", "pair", "heic", "status", "score", "grade", "scope", "dl_prob",
               "exif_delta", "meta_status", "meta_detail", "short_side", "sec"]
SUMMARY_FIELDS = ["name", "route", "label", "source", "n", "rejected", "ai_verdict_rate", "dl_ai_rate", "mean_score",
                  "median_score", "auc_score", "auc_dl"]


# 폴더 이름 → (경로, 라벨). "kakao-real" → ("kakao", "real"), "ai" → ("orig", "ai")
def parse_folder(name: str) -> tuple[str, str] | None:
    route, _, label = name.lower().rpartition("-")
    if label not in ("real", "ai"):
        return None
    return route or "orig", label


# 서버에 넣을 바이트 (HEIC → JPEG 95, EXIF 유지)
def server_bytes(path: Path) -> tuple[bytes, bool]:
    raw = path.read_bytes()
    if path.suffix.lower() not in (".heic", ".heif"):
        return raw, False
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=95, exif=im.info.get("exif") or b"")
    return buf.getvalue(), True


# 짝 찾기용 썸네일 (회전 보정 → 흑백 24×24, 0~1) + 가로세로 비율
def thumb(path: Path) -> tuple[np.ndarray, float]:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        ratio = im.width / im.height
        return np.asarray(im.resize((24, 24), Image.BILINEAR), dtype=np.float32) / 255.0, ratio


# 출처 추정 (원본만): --source 지정 → 실사 = EXIF 기기, AI = C2PA 발급자 또는 파일 이름
def guess_source(label: str, path: Path, meta_detail: str, exif_model: str, overrides: list[tuple[str, str]]) -> str:
    for pattern, source in overrides:
        if fnmatch.fnmatch(path.name.lower(), pattern.lower()):
            return source
    name = path.stem.lower()
    if label == "real":
        return exif_model or "unknown"
    if "gemini" in name or "(Google)" in meta_detail:
        return "gemini"
    if name.startswith("gpt") or "(OpenAI)" in meta_detail:
        return "gpt"
    return "unknown"


def exif_model(path: Path) -> str:
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            return f"{ex.get(0x010F, '')} {ex.get(0x0110, '')}".strip()
    except Exception:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="실환경 테스트셋 평가 (실제 모드 Stage 0~5)")
    ap.add_argument("--dir", required=True, help="테스트셋 폴더 (real/, ai/, kakao-real/, kakao-ai/ ...)")
    ap.add_argument("--name", required=True, help="결과 이름 (artifacts/eval/<name>/, experiments/eval/<name>.csv)")
    ap.add_argument("--onnx", default=str(MODELS_DIR / "detector.onnx"))
    ap.add_argument("--source", action="append", default=[], metavar="패턴=출처",
                    help='원본 파일 이름 패턴으로 출처 지정 (예: "1796*=gemini")')
    args = ap.parse_args()
    overrides = []
    for item in args.source:
        pattern, sep, source = item.partition("=")
        if not sep or not pattern or not source:
            sys.exit(f"--source 형식은 패턴=출처: {item}")
        overrides.append((pattern, source))

    root = resolve(args.dir)
    files: list[tuple[Path, str, str]] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        parsed = parse_folder(d.name)
        if parsed is None:
            print(f"건너뜀 (폴더 이름 규칙 아님): {d.name}")
            continue
        files += [(p, *parsed) for p in sorted(d.rglob("*")) if p.is_file() and p.suffix.lower() in EXTS]
    if not files:
        sys.exit(f"이미지가 없습니다: {root}")
    print(f"이미지 {len(files)}장")

    # 1) 원본마다 출처 추정, 경로 파일은 내용으로 원본과 짝짓기
    thumbs = {p: thumb(p) for p, _, _ in files}
    origin: dict[Path, tuple[str, str]] = {}  # 원본 → (출처, 짝 id)
    origin_label: dict[Path, str] = {}  # 원본 → 라벨 (라벨 폴더 아래 기기별 하위 폴더가 있어도 됨)
    for p, route, label in files:
        if route == "orig":
            origin_label[p] = label
            raw, _ = server_bytes(p)
            m = analyze_metadata(raw, Image.open(io.BytesIO(raw)).info.get("exif"), "image/jpeg")
            origin[p] = (guess_source(label, p, m.detail, exif_model(p), overrides), f"{label}{len(origin):03d}")
    pair_of: dict[Path, Path | None] = {}
    for p, route, label in files:
        if route == "orig":
            pair_of[p] = p
            continue
        t, ratio = thumbs[p]
        best, best_d = None, float("inf")
        for o in origin:
            if origin_label[o] != label:
                continue
            ot, oratio = thumbs[o]
            if abs(np.log(ratio / oratio)) > 0.05:
                continue
            dist = float(np.abs(t - ot).mean())
            if dist < best_d:
                best, best_d = o, dist
        pair_of[p] = best if best_d <= PAIR_MAX_DIST else None
    unpaired = [p for p, v in pair_of.items() if v is None]
    print(f"짝 찾음 {sum(v is not None for v in pair_of.values()) - len(origin)}장 · 못 찾음 {len(unpaired)}장")

    # 2) 실제 모드 파이프라인 (서버와 같은 함수, 결과 이미지는 임시 폴더)
    #    → 점수 방식은 서버와 같음: SCORE_MODE=meta 면 backend/models 의 META_CLASSIFIER_FILE, 못 읽으면 dl (서버 main.py 와 같은 규칙)
    settings = Settings()
    models = LoadedModels(onnx_session=stage3_model.load_model(Path(args.onnx)), score_mode=settings.SCORE_MODE)
    if models.score_mode == stage4_ensemble.SCORE_MODE_META:
        try:
            models.meta_classifier = stage4_ensemble.load_meta_classifier(MODELS_DIR / settings.META_CLASSIFIER_FILE)
        except (FileNotFoundError, OSError, ValueError) as e:
            print(f"메타 분류기를 못 불러와 dl 방식으로 평가: {e}")
            models.score_mode = stage4_ensemble.SCORE_MODE_DL
    print(f"점수 방식: {models.score_mode}")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for n, (p, route, label) in enumerate(files, 1):
            raw, heic = server_bytes(p)
            t0 = time.time()
            o = pair_of[p]
            source, pair = origin[o] if o is not None else ("no_original", "")
            base = {"path": rel(p), "label": label, "route": route, "source": source, "pair": pair, "heic": int(heic)}
            try:
                pre = preprocess_bytes(raw)
            except AppError as e:  # 서버가 400 으로 거부하는 파일
                rows.append({**base, "status": "rejected", "meta_detail": e.message})
                continue
            paths = ArtifactPaths.for_id(f"ft{n}", pre.ext)
            paths = ArtifactPaths(*(Path(tmp) / x.name for x in (paths.original, paths.gradcam, paths.ela, paths.ghost)))
            r = orchestrator._run_production(pre, f"ft{n}", models, paths)
            exif_row = r.breakdown[3]
            rows.append({
                **base, "status": "ok",
                "score": r.authenticity_score, "grade": r.grade.value, "scope": r.manipulation_scope.value,
                "dl_prob": r.metrics.dl_human_prob, "exif_delta": exif_row.delta, "meta_status": r.metrics.meta_status_code,
                "meta_detail": exif_row.detail, "short_side": min(pre.width, pre.height), "sec": round(time.time() - t0, 2),
            })
            if n % 20 == 0 or n == len(files):
                print(f"  {n}/{len(files)}")

    out_dir = ML_DIR / "artifacts" / "eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "preds.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=PRED_FIELDS)
        w.writeheader()
        w.writerows(rows)

    # 3) 요약: 경로 × 라벨 (전체 + 출처별). AUC 는 같은 경로의 실사 vs AI
    summary = []
    by = defaultdict(list)
    for r in rows:
        by[(r["route"], r["label"], "all")].append(r)
        by[(r["route"], r["label"], r["source"])].append(r)
    for (route, label, source), all_rs in sorted(by.items()):
        rs = [r for r in all_rs if r["status"] == "ok"]
        if not rs:
            continue
        sc = np.array([r["score"] for r in rs], dtype=float)
        dl = np.array([r["dl_prob"] for r in rs], dtype=float)
        line = {"name": args.name, "route": route, "label": label, "source": source, "n": len(rs),
                "rejected": len(all_rs) - len(rs),
                "ai_verdict_rate": round(float((sc < AI_VERDICT_MAX).mean()), 3),
                "dl_ai_rate": round(float((dl < 0.5).mean()), 3),
                "mean_score": round(float(sc.mean()), 1), "median_score": float(np.median(sc)),
                "auc_score": "", "auc_dl": ""}
        if source == "all" and label == "real":
            ai = [r for r in rows if r["route"] == route and r["label"] == "ai" and r["status"] == "ok"]
            if ai:
                line["auc_score"] = round(auc(sc, np.array([r["score"] for r in ai], float)), 3)
                line["auc_dl"] = round(auc(dl, np.array([r["dl_prob"] for r in ai], float)), 3)
        summary.append(line)
    out = ML_DIR / "experiments" / "eval" / f"{args.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summary)

    print(f"\n{'경로':<8}{'라벨':<6}{'출처':<34}{'장수':>4}{'AI판정':>8}{'딥러닝만':>8}{'평균점수':>8}{'AUC':>7}")
    for s in summary:
        print(f"{s['route']:<8}{s['label']:<6}{s['source'][:32]:<34}{s['n']:>4}{s['ai_verdict_rate'] * 100:>7.0f}%"
              f"{s['dl_ai_rate'] * 100:>7.0f}%{s['mean_score']:>8}{s['auc_score']!s:>7}")
    print(f"\n저장: {rel(out_dir / 'preds.csv')} (커밋 안 함), {rel(out)}")


if __name__ == "__main__":
    main()
