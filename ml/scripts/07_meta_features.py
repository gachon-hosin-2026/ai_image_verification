# 7단계 — 메타 분류기(Stage 4) 학습용 피처 만들기
# 1. manifest 의 이미지마다 backend 의 Stage 0~3 코드를 그대로 불러서 Stage 4 입력 7개를 계산
#    (Stage 0 preprocess_bytes → Stage 1 메타데이터 → Stage 2 FFT·ELA → Stage 3 detector.onnx)
#    → 서버와 계산 방식이 어긋날 수 없음. 피처 이름·순서도 backend stage4_ensemble.FEATURE_ORDER 를 씀
# 2. 기본은 세트 B(메타 분류기 학습)·C(테스트)·D(처음 보는 생성기)만 계산. A 는 헤드 학습에 쓴 세트라 제외
# 3. 결과 CSV 에 한 줄씩 바로 추가 → 중간에 끊겨도 다시 실행하면 이어서 계산 (같은 path 는 건너뜀)
# 4. backend 패키지가 필요함: pip install -r ../backend/requirements.txt (ml/.venv 에 같이 설치)
# 5. detector.onnx 는 서비스에 넣을 모델과 같은 파일, manifest 는 그 모델을 학습한 것과 같은 base 에서 나온 것
#    (다른 데이터면 세트 B·C 가 헤드 학습 데이터와 겹칠 수 있음)
#
# 사용 예 (ml/ 폴더):
#   python scripts/07_meta_features.py --manifest data/manifests/augmented.csv \
#     --onnx artifacts/exp013_ensemble/detector.onnx --out artifacts/meta/exp013/features.csv
#   GPU 로 돌리려면 끝에 --gpu (onnxruntime-gpu + CUDA 빌드 torch 필요)
#   딥러닝 모델만 바꿨을 때: --reuse <예전 features.csv> → Stage 1·2 값은 그대로 가져오고 dl_human_prob 만 새로 계산
#     (Stage 1·2 는 딥러닝 모델과 무관. 예전 CSV 에 있는 사진만 계산)
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ML_DIR.parent / "backend"
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from common import SPLIT_META, SPLIT_TEST, SPLIT_UNSEEN, read_manifest, resolve  # noqa: E402

try:
    from app.pipeline import stage1_metadata, stage2_forensics, stage3_model  # noqa: E402
    from app.pipeline.stage0_preprocess import preprocess_bytes  # noqa: E402
    from app.pipeline.stage4_ensemble import FEATURE_ORDER  # noqa: E402
except ImportError as e:
    sys.exit(f"backend 패키지를 불러오지 못함: {e}\n→ pip install -r ../backend/requirements.txt")

INFO_FIELDS = ["path", "label", "split", "variant", "generator", "source"]
FIELDS = INFO_FIELDS + list(FEATURE_ORDER)


# 이미지 1장 → Stage 4 입력 7개 (orchestrator._run_production 과 같은 순서·같은 함수)
def extract(raw: bytes, session, tmp: Path) -> dict[str, float]:
    pre = preprocess_bytes(raw)
    meta = stage1_metadata.analyze_metadata(pre.raw_bytes, pre.exif_bytes, pre.mime)
    forensics = stage2_forensics.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp / "ela.png")
    model = stage3_model.run_model(session, pre.model_tensor, pre.original_rgb, tmp / "gradcam.png")
    return {
        "dl_human_prob": model.dl_human_prob,
        "fft_hf_ratio": forensics.fft_hf_ratio,
        "fft_slope": forensics.fft_slope,
        "ela_mean": forensics.ela_mean,
        "ela_std": forensics.ela_std,
        "ela_top5_concentration": forensics.ela_top5_concentration,
        "meta_status_code": float(meta.status_code),
    }


# --workers 용: 모델을 뺀 나머지 (Stage 0~2 + 모델 입력 만들기) 를 CPU 프로세스에서 계산
# 1. 원본이 큰 사진(8MP 등)은 전처리·ELA 가 장당 1~3초 → 여러 프로세스로 나누고, GPU 모델은 메인 프로세스 하나만 씀
# 2. 모델 입력은 stage3_model.prepare_input (run_model 이 쓰는 함수 그대로) → 점수 계산은 extract 와 같음
#    → 다른 점: 히트맵 그림을 만들지 않음 (점수와 무관한 표시용)
_TMP: Path | None = None


def _cpu_part(path: str) -> tuple[str, dict | None, object, str]:
    global _TMP
    if _TMP is None:
        _TMP = Path(tempfile.mkdtemp())
    try:
        pre = preprocess_bytes(resolve(path).read_bytes())
        meta = stage1_metadata.analyze_metadata(pre.raw_bytes, pre.exif_bytes, pre.mime)
        fo = stage2_forensics.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, _TMP / "ela.png")
        x, _ = stage3_model.prepare_input(pre.original_rgb)
        if x is None:
            x = pre.model_tensor
        feats = {"fft_hf_ratio": fo.fft_hf_ratio, "fft_slope": fo.fft_slope, "ela_mean": fo.ela_mean,
                 "ela_std": fo.ela_std, "ela_top5_concentration": fo.ela_top5_concentration,
                 "meta_status_code": float(meta.status_code)}
        return path, feats, x, ""
    except Exception as e:  # 형식 오류·깨진 파일 등 → 서버도 400 으로 거절하는 이미지
        return path, None, None, type(e).__name__


# --reuse 용: 모델 입력만 만듦 (Stage 1·2 는 예전 CSV 값을 씀)
def _dl_input(path: str) -> tuple[str, dict | None, object, str]:
    try:
        pre = preprocess_bytes(resolve(path).read_bytes())
        x, _ = stage3_model.prepare_input(pre.original_rgb)
        return path, {}, pre.model_tensor if x is None else x, ""
    except Exception as e:
        return path, None, None, type(e).__name__


def _p_real(session, x) -> float:
    names = [o.name for o in session.get_outputs()]
    out = dict(zip(names, session.run(None, {session.get_inputs()[0].name: x})))
    return round(stage3_model._clip01(float(out["p_real"].reshape(-1)[0])), 4)  # run_model 과 같은 반올림


# --gpu 일 때 모델 세션 만들기 (ml 에서만 씀, 서버는 계속 CPU)
# 1. torch(CUDA 빌드)에 들어 있는 CUDA·cuDNN 라이브러리를 먼저 불러옴 → CUDA 를 따로 설치하지 않아도 됨
# 2. CUDA 를 못 쓰면 조용히 CPU 로 바뀌지 않고 멈춤 → 느린 CPU 로 몇 시간 도는 일을 막음
# 3. 출력 이름·입력 개수 검사는 stage3_model.load_model 과 같음. GPU 계산값은 CPU 와 소수점 아래 아주 작게 다를 수 있음
def gpu_session(model_path: Path):
    import onnxruntime as ort

    try:
        import torch  # noqa: F401  (CUDA DLL 을 프로세스에 올리는 용도)
    except ImportError:
        pass
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        sys.exit("CUDA 를 쓸 수 없음: pip install onnxruntime-gpu (onnxruntime 은 먼저 지우기) 후 다시 실행")
    # use_tf32=0: 30xx 이상 GPU 의 빠른 근사 곱셈(TF32)을 끔 → CPU(서비스) 계산값과 더 가깝게
    cuda = ("CUDAExecutionProvider", {"use_tf32": 0})
    session = ort.InferenceSession(str(model_path), providers=[cuda, "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        sys.exit(f"GPU 세션을 만들지 못함 (실제 사용: {session.get_providers()})")
    outputs = [o.name for o in session.get_outputs()]
    if len(session.get_inputs()) != 1 or "p_real" not in outputs:
        sys.exit(f"모델 형식이 다릅니다 (입력 1개 + 출력 p_real 필요). 출력: {outputs}")
    print("딥러닝 모델: GPU (CUDAExecutionProvider)")
    return session


# manifest 의 각 이미지에 서버 Stage 1~3 을 돌려 메타 분류기 피처 CSV 작성
def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4 메타 분류기용 피처 CSV 만들기 (backend 코드 사용)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--onnx", required=True, help="서비스에 넣을 detector.onnx")
    ap.add_argument("--out", required=True, help="결과 CSV (있으면 이어서 계산)")
    ap.add_argument("--splits", default=f"{SPLIT_META},{SPLIT_TEST},{SPLIT_UNSEEN}")
    ap.add_argument("--variants", default="", help="쉼표로 구분 (비우면 전부)")
    ap.add_argument("--limit", type=int, default=0, help="세트·변형마다 최대 장수 (0 = 전부, 연습용)")
    ap.add_argument("--gpu", action="store_true", help="딥러닝 모델을 GPU(CUDA)로 실행 (onnxruntime-gpu 필요)")
    ap.add_argument("--shard", default="", help="k/n: n 개로 나눈 것 중 k 번째(0부터)만 → 여러 프로세스로 동시에 돌릴 때 (--out 은 따로)")
    ap.add_argument("--workers", type=int, default=0, help="Stage 0~2 를 나눠 돌릴 CPU 프로세스 수 (0 = 한 프로세스에서 전부)")
    ap.add_argument("--reuse", default="", help="예전 피처 CSV → Stage 1·2 값을 가져오고 dl_human_prob 만 새로 계산 (--workers 필요)")
    args = ap.parse_args()

    splits = set(args.splits.split(","))
    variants = set(filter(None, args.variants.split(",")))
    rows = [r for r in read_manifest(resolve(args.manifest))
            if r["split"] in splits and (not variants or r.get("variant", "orig") in variants)]
    if args.limit:
        seen: Counter = Counter()
        kept = []
        for r in rows:
            key = (r["split"], r.get("variant", "orig"), r["label"])
            if seen[key] < args.limit:
                seen[key] += 1
                kept.append(r)
        rows = kept
    reuse: dict[str, dict] = {}
    if args.reuse:
        if not args.workers:
            sys.exit("--reuse 는 --workers 와 같이 쓰기")
        with open(resolve(args.reuse), newline="", encoding="utf-8") as f:
            reuse = {r["path"]: r for r in csv.DictReader(f)}
        rows = [r for r in rows if r["path"] in reuse]
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        rows = rows[k::n]

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    new_file = not out.exists() or out.stat().st_size == 0  # 머리줄은 새 파일일 때만 (0장으로 끝난 파일에 두 번 쓰지 않게)
    if out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            done = {r["path"] for r in csv.DictReader(f)}
    todo = [r for r in rows if r["path"] not in done]
    print(f"대상 {len(rows)}장 (이미 계산 {len(rows) - len(todo)}장) → {len(todo)}장 계산")

    session = gpu_session(resolve(args.onnx)) if args.gpu else stage3_model.load_model(resolve(args.onnx))
    failed: Counter = Counter()
    t0 = time.time()
    if args.workers:
        from multiprocessing import Pool

        by_path = {r["path"]: r for r in todo}
        with Pool(args.workers) as pool, open(out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            part = _dl_input if reuse else _cpu_part
            for i, (path, feats, x, err) in enumerate(pool.imap_unordered(part, list(by_path), chunksize=2), 1):
                if feats is None:
                    failed[err] += 1
                else:
                    r = by_path[path]
                    if reuse:
                        feats = {k: reuse[path][k] for k in FEATURE_ORDER if k != "dl_human_prob"}
                    w.writerow({**{k: r.get(k, "") for k in INFO_FIELDS}, "dl_human_prob": _p_real(session, x), **feats})
                if i % 200 == 0 or i == len(todo):
                    f.flush()
                    rate = i / (time.time() - t0)
                    print(f"  {i}/{len(todo)}  ({rate:.1f}장/초, 남은 시간 약 {(len(todo) - i) / rate / 60:.0f}분)", flush=True)
        if failed:
            print(f"실패(건너뜀): {dict(failed)}")
        print(f"저장: {out}")
        return

    with tempfile.TemporaryDirectory() as td, open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, r in enumerate(todo, 1):
            try:
                feats = extract(resolve(r["path"]).read_bytes(), session, Path(td))
            except Exception as e:  # 형식 오류·깨진 파일 등 → 서버도 400 으로 거절하는 이미지
                failed[type(e).__name__] += 1
                continue
            w.writerow({**{k: r.get(k, "") for k in INFO_FIELDS}, **feats})
            if i % 200 == 0 or i == len(todo):
                f.flush()
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(todo)}  ({rate:.1f}장/초, 남은 시간 약 {(len(todo) - i) / rate / 60:.0f}분)")

    if failed:
        print(f"실패(건너뜀): {dict(failed)}")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
