# 7b단계 — 메타 분류기 실험용 추가 피처 (딥러닝 모델 없이 이미지에서 바로 계산, CPU 여러 프로세스)
# 배경: 09_meta_diagnose.py 결과 FFT·ELA 는 딥러닝과 상관이 거의 없고(|r| ≤ 0.16) 헷갈리는 구간에서 AUC 를 올림
#       → 지금 FFT 스칼라 2개보다 자세한 스펙트럼, 사진이 어떤 상태인지 알려 주는 맥락 피처를 더하면 나아지는지 실험
# 1. 2-2 스펙트럼 피처 (spec_*)
#    a. 가운데 정사각형(최대 1024, 리사이즈 없음) → 흑백 → Hann 창(가장자리 경계 때문에 생기는 십자 무늬 줄임) → FFT → log 에너지
#    b. spec_r00..spec_rNN: 반경을 0~1 로 맞춘 뒤 --bins 칸으로 나눈 칸별 평균 log 에너지 − 첫 칸(가장 낮은 주파수) 값
#       → 사진 밝기·대비와 상관없이 "주파수가 높아질수록 얼마나 떨어지나" 의 모양만 남김
#    c. spec_peak_max·spec_peak_p999: log 에너지 − 가우시안으로 뭉갠 log 에너지 (반경 0.1 이상) 의 최댓값·99.9% 값
#       → 업샘플링·생성기 격자가 남기는 주기 피크(좁고 뾰족한 점) 세기. 원형 평균(b)은 이 점을 뭉개서 못 봄
# 2. 2-1 맥락 피처 (ctx_*) — 파일을 한 번 읽을 때 같이 계산
#    ctx_jpeg·ctx_png·ctx_webp (원래 형식), ctx_jpeg_q (common.jpeg_quality, 모르면 0) + ctx_q_known,
#    ctx_log_short (짧은 변 log2), ctx_dq_trace (backend ela_dq 상태가 "ok" = 이중 압축 흔적 있음),
#    ctx_dq_top (흔적이 있을 때 판단 보류가 아닌 칸 z 의 상위 5% 평균, 없으면 0)
#    → FFT·ELA 값이 어떤 상황에서 믿을 만한지(예: 2배 확대본에서 FFT 방향이 뒤집힘) 분류기가 같이 보게 함
# 3. 결과 CSV: path + 위 피처. 07 의 features.csv 와 path 로 이어 붙여 씀 (10_meta_experiment.py)
#    → 줄 단위로 바로 추가, 중간에 끊겨도 다시 실행하면 이어서 계산
# 4. 이 스크립트는 backend 점수 계산을 바꾸지 않음 (ela_dq 는 읽기만)
#
# 사용 예 (ml/ 폴더):
#   python scripts/07b_spectrum_features.py --manifest data/manifests/augmented.csv --out artifacts/meta/exp013/extra.csv
from __future__ import annotations

import argparse
import csv
import io
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ML_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ML_DIR.parent / "backend"
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from common import SPLIT_META, SPLIT_TEST, SPLIT_UNSEEN, jpeg_quality, read_manifest, resolve  # noqa: E402

try:
    from app.pipeline import ela_dq  # noqa: E402
except ImportError as e:
    sys.exit(f"backend 코드를 불러오지 못함: {e}\n→ pip install -r ../backend/requirements.txt")

CROP = 1024          # stage2 FFT_CROP_SIZE 와 같음
MIN_SIDE = 64
PEAK_R_MIN = 0.1     # 이 반경(0~1) 안쪽은 사진 내용 에너지가 커서 피크 계산에서 뺌
PEAK_SIGMA = 3.0     # 뭉갤 때 가우시안 폭 (칸) → 이보다 좁은 점만 피크로 남음
DQ_TOP = 0.05
CTX = ["ctx_jpeg", "ctx_png", "ctx_webp", "ctx_jpeg_q", "ctx_q_known", "ctx_log_short", "ctx_dq_trace", "ctx_dq_top"]


def spec_names(bins: int) -> list[str]:
    return [f"spec_r{i:02d}" for i in range(bins)] + ["spec_peak_max", "spec_peak_p999"]


# 스펙트럼 피처 (위 1번)
def spectrum(rgb: np.ndarray, bins: int) -> list[float]:
    h, w = rgb.shape[:2]
    side = min(h, w, CROP)
    if side < MIN_SIDE:
        return [0.0] * (bins + 2)
    top, left = (h - side) // 2, (w - side) // 2
    gray = cv2.cvtColor(np.ascontiguousarray(rgb[top:top + side, left:left + side]), cv2.COLOR_RGB2GRAY).astype(np.float64)
    gray -= gray.mean()
    win = np.hanning(side)
    logp = np.log(np.abs(np.fft.fftshift(np.fft.fft2(gray * np.outer(win, win)))) ** 2 + 1e-8)

    c = side // 2
    yy, xx = np.indices(logp.shape)
    rn = np.hypot(yy - c, xx - c) / c  # 0~1 (모서리는 1 넘음 → 뺌)
    inside = (rn > 0) & (rn <= 1)
    idx = np.minimum((rn[inside] * bins).astype(np.int64), bins - 1)
    s = np.bincount(idx, weights=logp[inside], minlength=bins)
    n = np.bincount(idx, minlength=bins)
    prof = s / np.maximum(n, 1)
    prof = prof - prof[0]

    resid = logp - cv2.GaussianBlur(logp, (0, 0), PEAK_SIGMA)
    ring = resid[(rn >= PEAK_R_MIN) & (rn <= 1)]
    return [*map(float, prof), float(ring.max()), float(np.percentile(ring, 99.9))]


# 맥락 피처 (위 2번)
def context(img: Image.Image, raw: bytes) -> list[float]:
    fmt = img.format or ""
    q = jpeg_quality(img)
    status, maps = ela_dq.dq_map_status(raw)
    top = 0.0
    if status == ela_dq.DQ_OK and maps is not None:
        z, hold = maps
        vals = np.sort(z[~hold].ravel())
        if vals.size:
            top = float(vals[-max(1, int(math.ceil(vals.size * DQ_TOP))):].mean())
    return [
        float(fmt in ("JPEG", "MPO")), float(fmt == "PNG"), float(fmt == "WEBP"),
        float(q or 0), float(q is not None), math.log2(max(1, min(img.size))),
        float(status == ela_dq.DQ_OK), top,
    ]


# 한 장 처리 (프로세스 풀에서 부름) → (path, 피처 또는 None, 오류 이름)
def work(job: tuple[str, int]) -> tuple[str, list[float] | None, str]:
    path, bins = job
    try:
        raw = resolve(path).read_bytes()
        img = Image.open(io.BytesIO(raw))
        img.load()
        ctx = context(img, raw)
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return path, ctx + spectrum(rgb, bins), ""
    except Exception as e:  # 깨진 파일 등 → 07 도 건너뛴 이미지
        return path, None, type(e).__name__


def main() -> None:
    ap = argparse.ArgumentParser(description="메타 분류기 실험용 스펙트럼·맥락 피처")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="결과 CSV (있으면 이어서 계산)")
    ap.add_argument("--splits", default=f"{SPLIT_META},{SPLIT_TEST},{SPLIT_UNSEEN}")
    ap.add_argument("--bins", type=int, default=48, help="반경 칸 수 (32~64)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 이 장수만 (0 = 전부, 연습용)")
    args = ap.parse_args()

    splits = set(args.splits.split(","))
    rows = [r for r in read_manifest(resolve(args.manifest)) if r["split"] in splits]
    if args.limit:
        rows = rows[: args.limit]
    fields = ["path", *CTX, *spec_names(args.bins)]

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != fields:
                sys.exit(f"기존 {out} 의 칸이 다름 (--bins 가 바뀌었는지 확인) → 다른 --out 을 쓰거나 지우고 다시")
            done = {r["path"] for r in rd}
    todo = [r["path"] for r in rows if r["path"] not in done]
    print(f"대상 {len(rows)}장 (이미 계산 {len(rows) - len(todo)}장) → {len(todo)}장 계산, 프로세스 {args.workers}개")

    failed: dict[str, int] = {}
    t0 = time.time()
    with open(out, "a", newline="", encoding="utf-8") as f, Pool(args.workers) as pool:
        w = csv.writer(f)
        if not done:
            w.writerow(fields)
        for i, (path, feats, err) in enumerate(pool.imap_unordered(work, [(p, args.bins) for p in todo], chunksize=8), 1):
            if feats is None:
                failed[err] = failed.get(err, 0) + 1
            else:
                w.writerow([path, *(f"{v:.6g}" for v in feats)])
            if i % 500 == 0 or i == len(todo):
                f.flush()
                rate = i / max(time.time() - t0, 1e-9)
                print(f"  {i}/{len(todo)}  ({rate:.1f}장/초, 남은 시간 약 {(len(todo) - i) / rate / 60:.0f}분)", flush=True)
    if failed:
        print(f"건너뜀: {failed}")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
