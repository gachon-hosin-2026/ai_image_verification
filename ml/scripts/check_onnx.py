# 서버용 detector.onnx 를 서버와 같은 전처리로 직접 돌려 보는 간단한 점검 도구 (backend 설치 없이 onnxruntime 만 있으면 됨)
# 1. 전처리 = backend stage3_model.prepare_input 과 같음
#    짧은 변 288 초과 → 288 로 축소(LANCZOS), 256 미만 → 256 으로 확대(BICUBIC) → 가운데 256 → 224(BICUBIC) → ImageNet 정규화
# 2. 폴더마다 정답(AI / 실사)을 정해 주면, 원본과 JPEG75 재압축본의 정답률을 보여 줌
#    --auto 폴더는 확장자로 정답을 정함 (JPG·HEIC = 실사, PNG·WEBP = AI). 폰 사진 + AI 생성 PNG 를 섞어 둔 폴더용
# 3. 실사 확률 0.5 이상 = 실사로 판정 (서비스 점수 기준과 별개, 모델만 보는 점검)
# 4. 서버 경로 전체(Stage 0 회전 보정 포함)로 많은 이미지를 시험할 때는 eval_service.py 를 쓰세요
#
# 사용 예 (ml/ 폴더):
#   python scripts/check_onnx.py --onnx artifacts/exp013_ensemble/detector.onnx --ai ../ai_test --real ../my_photos
#   python scripts/check_onnx.py --onnx ../backend/models/detector.onnx --auto data/raw/photos --list
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

try:  # 아이폰 HEIC (선택)
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

Image.MAX_IMAGE_PIXELS = None  # 2억 화소 폰 사진도 열기
EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp")
REAL_EXTS = (".jpg", ".jpeg", ".heic", ".heif")
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
RESIZE_SHORT, CROP_SIZE, INPUT_SIZE = 288, 256, 224


# backend stage3_model.prepare_input 과 같은 전처리 → (3, 224, 224)
def prepare(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) > RESIZE_SHORT:
        s = RESIZE_SHORT / min(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        w, h = img.size
    if min(w, h) < CROP_SIZE:
        s = CROP_SIZE / min(w, h)
        img = img.resize((max(CROP_SIZE, round(w * s)), max(CROP_SIZE, round(h * s))), Image.BICUBIC)
        w, h = img.size
    left, top = (w - CROP_SIZE) // 2, (h - CROP_SIZE) // 2
    img = img.crop((left, top, left + CROP_SIZE, top + CROP_SIZE)).resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    a = np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0
    return (a - MEAN) / STD


# JPEG 품질 q 로 한 번 더 압축 (카톡·SNS 재압축 흉내)
def jpeg(img: Image.Image, q: int = 75) -> Image.Image:
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue()))


# 폴더 하나의 원본·JPEG75 정답률 출력 (--list 면 사진마다 실사 확률도)
def check_folder(sess, folder: Path, label: str, show: bool) -> None:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        print(f"{folder}: 이미지 없음")
        return
    hits: dict[str, list[bool]] = {"원본": [], "JPEG75": []}
    for p in files:
        truth = label if label != "auto" else ("실사" if p.suffix.lower() in REAL_EXTS else "AI")
        with Image.open(p) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        probs = {}
        for v, x in (("원본", img), ("JPEG75", jpeg(img))):
            pr = float(sess.run(None, {"input": prepare(x)[None]})[0].reshape(-1)[0])
            probs[v] = pr
            hits[v].append((pr >= 0.5) == (truth == "실사"))
        if show:
            print(f"  {p.name:40s} 정답 {truth:3s} · 실사 확률 원본 {probs['원본']:.2f} / JPEG75 {probs['JPEG75']:.2f}")
    print(f"{str(folder):40s} {len(files):4d}장 · 정답 {label:4s} · 원본 {np.mean(hits['원본']):.1%} · JPEG75 {np.mean(hits['JPEG75']):.1%}")


# 인자 읽기 → 모델 불러오기 → 폴더마다 점검
def main() -> None:
    ap = argparse.ArgumentParser(description="detector.onnx 를 서버 전처리로 폴더별 점검")
    ap.add_argument("--onnx", required=True, help="detector.onnx 경로")
    ap.add_argument("--ai", nargs="*", default=[], help="전부 AI 인 폴더들")
    ap.add_argument("--real", nargs="*", default=[], help="전부 실사인 폴더들")
    ap.add_argument("--auto", nargs="*", default=[], help="확장자로 정답을 정할 폴더들 (JPG·HEIC = 실사, PNG·WEBP = AI)")
    ap.add_argument("--list", action="store_true", help="사진마다 실사 확률도 출력")
    args = ap.parse_args()
    if not (args.ai or args.real or args.auto):
        ap.error("--ai / --real / --auto 중 하나 이상에 폴더를 주세요")

    sess = ort.InferenceSession(args.onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    for label, folders in (("AI", args.ai), ("실사", args.real), ("auto", args.auto)):
        for d in folders:
            folder = Path(d)
            if folder.is_dir():
                check_folder(sess, folder, label, args.list)
            else:
                print(f"{folder}: 폴더 없음")


if __name__ == "__main__":
    main()
