# 이미지 파일 형식 조사 도구 (중고거래 앱·메신저가 사진을 어떻게 바꾸는지 확인용)
# 1. 폴더 안 이미지마다 형식·해상도·파일 크기·JPEG 품질·크로마 서브샘플링·EXIF 남았는지를 표로 뽑음
# 2. 파일 이름이 "묶음이름_경로.확장자" (예: hosun_s23_01_orig.jpg, hosun_s23_01_bunjang.jpg) 이면
#    같은 묶음의 orig 와 비교해서 "얼마나 줄었는지(배율)" 도 계산함
# 3. 결과는 화면 표 + CSV 로 저장 → 우리 학습 범위(짧은 변 256~320 축소, JPEG 60~95)와 비교하는 데 씀
# ⚠️ 분석만 함. 이미지를 학습·시험 데이터로 복사하거나 바꾸지 않음
#
# 사용 예:
#   python scripts/inspect_images.py --dir "D:\realtest\platform" --out experiments/platform_inspect.csv
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import _ijg_tables, jpeg_quality  # noqa: E402

Image.MAX_IMAGE_PIXELS = None  # 2억 화소 폰 사진도 머리 정보는 읽을 수 있게 (픽셀은 안 풀음)

# 아이폰 원본(HEIC) 읽기: pillow-heif 가 설치돼 있으면 사용 (pip install pillow-heif), 없으면 "열기 실패" 로 표시
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

# 학습·서버 범위 (00_prepare_debias.py, backend stage3_model.py) → 요약에서 범위 밖 비율을 보여 줌
TRAIN_SHORT_MIN = 256   # 서버는 이보다 작으면 확대함
TRAIN_Q_MIN = 60        # 학습 JPEG 품질 하한

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif", ".gif", ".bmp"}
ORIG_TAGS = {"orig", "original", "원본"}
SAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}


# JPEG 품질 추정
# 1. 표준(IJG) 양자화표와 거의 같으면 그 품질을 그대로 (exact)
# 2. 앱이 자기만의 표를 쓰면 가장 가까운 표준 품질과 평균 차이를 같이 적음 (approx, 차이가 클수록 덜 정확)
def estimate_quality(img: Image.Image) -> tuple[str, str]:
    q = jpeg_quality(img)
    if q is not None:
        return str(q), "exact"
    tables = getattr(img, "quantization", None)
    if not tables or 0 not in tables:
        return "", ""
    lum = np.array(tables[0], dtype=np.float32)
    best_q, best_err = None, float("inf")
    for cand, ref in _ijg_tables().items():
        err = float(np.abs(lum - ref).mean())
        if err < best_err:
            best_q, best_err = cand, err
    return f"~{best_q}", f"approx(err {best_err:.1f})"


# EXIF 에서 카메라 정보·위치 정보가 남았는지
def exif_info(img: Image.Image) -> tuple[str, str]:
    try:
        exif = img.getexif()
    except Exception:
        return "읽기 실패", ""
    if not exif:
        return "없음", "없음"
    make = str(exif.get(0x010F, "")).strip()
    model = str(exif.get(0x0110, "")).strip()
    camera = (f"{make} {model}").strip() or "있음(카메라 정보 X)"
    try:
        gps = "있음" if exif.get_ifd(0x8825) else "없음"
    except Exception:
        gps = "?"
    return camera, gps


# 사진 1장의 형식·크기·JPEG 품질·메타데이터 정리
def inspect(path: Path) -> dict:
    row = {"file": path.name, "size_kb": round(path.stat().st_size / 1024, 1)}
    try:
        with Image.open(path) as img:
            row["format"] = img.format or "?"
            w, h = img.size
            row["width"], row["height"], row["short_side"] = w, h, min(w, h)
            row["mode"] = img.mode
            if img.format == "JPEG":
                q, how = estimate_quality(img)
                row["jpeg_q"], row["q_how"] = q, how
                try:
                    from PIL import JpegImagePlugin
                    row["subsampling"] = SAMPLING.get(JpegImagePlugin.get_sampling(img), "?")
                except Exception:
                    row["subsampling"] = "?"
                row["progressive"] = "예" if img.info.get("progressive") or img.info.get("progression") else "아니오"
            row["exif_camera"], row["exif_gps"] = exif_info(img)
            row["icc"] = "있음" if img.info.get("icc_profile") else "없음"
    except Exception as e:  # HEIC 등 Pillow 가 못 여는 형식
        row["format"] = f"열기 실패 ({type(e).__name__})"
    return row


# "95" · "~83" → 95 · 83 (요약 비교용)
def _q_num(q: object) -> int:
    try:
        return int(str(q).lstrip("~"))
    except ValueError:
        return 999


# "묶음이름_경로" 로 나누기 (마지막 _ 뒤가 경로 이름)
def split_name(stem: str) -> tuple[str, str]:
    if "_" not in stem:
        return stem, ""
    group, route = stem.rsplit("_", 1)
    return group, route


# 폴더 안 사진을 모두 정리해서 CSV 로 저장
def main() -> None:
    ap = argparse.ArgumentParser(description="이미지 형식·해상도·JPEG 품질·EXIF 조사")
    ap.add_argument("--dir", required=True, help="조사할 폴더 (하위 폴더 포함)")
    ap.add_argument("--out", default="", help="CSV 저장 경로 (비우면 저장 안 함)")
    args = ap.parse_args()

    root = Path(args.dir)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"이미지가 없습니다: {root}")

    rows = []
    for p in files:
        r = inspect(p)
        r["group"], r["route"] = split_name(p.stem)
        rows.append(r)

    # 같은 묶음의 원본과 비교 → 짧은 변이 몇 배로 줄었는지
    originals = {r["group"]: r for r in rows if r["route"].lower() in ORIG_TAGS and "short_side" in r}
    for r in rows:
        o = originals.get(r["group"])
        if o and "short_side" in r and r is not o:
            r["scale_vs_orig"] = round(r["short_side"] / o["short_side"], 3)
            r["size_vs_orig"] = round(r["size_kb"] / o["size_kb"], 3) if o["size_kb"] else ""

    cols = ["file", "route", "format", "width", "height", "short_side", "size_kb", "jpeg_q", "q_how",
            "subsampling", "progressive", "exif_camera", "exif_gps", "icc", "scale_vs_orig", "size_vs_orig"]

    # 화면 표
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")) for c in cols))

    # 경로별 요약 (앱마다 결과가 일정한지)
    print("\n[경로별 요약]")
    by_route: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_route[r["route"] or "(이름규칙X)"].append(r)
    for route, rs in sorted(by_route.items()):
        fmts = sorted({str(r.get("format")) for r in rs})
        shorts = [r["short_side"] for r in rs if "short_side" in r]
        qs = sorted({str(r.get("jpeg_q")) for r in rs if r.get("jpeg_q")})
        exifs = sorted({str(r["exif_camera"]) for r in rs if r.get("exif_camera")})
        scales = [r["scale_vs_orig"] for r in rs if "scale_vs_orig" in r]
        line = f"- {route}: {len(rs)}장 · 형식 {fmts}"
        if shorts:
            line += f" · 짧은 변 {min(shorts)}~{max(shorts)}"
            small = sum(s < TRAIN_SHORT_MIN for s in shorts)
            if small:
                line += f" (⚠️ {TRAIN_SHORT_MIN} 미만 {small}장)"
        if scales:
            line += f" · 원본 대비 {min(scales)}~{max(scales)}배"
        if qs:
            line += f" · JPEG 품질 {qs}"
            low = sum(_q_num(r.get("jpeg_q")) < TRAIN_Q_MIN for r in rs if r.get("jpeg_q"))
            if low:
                line += f" (⚠️ {TRAIN_Q_MIN} 미만 {low}장)"
        gps = sum(r.get("exif_gps") == "있음" for r in rs)
        line += f" · EXIF {exifs[:3]}" + (f" · GPS 남음 {gps}장" if gps else "")
        print(line)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8-sig") as f:  # 엑셀에서 한글 안 깨지게
            w = csv.DictWriter(f, fieldnames=cols + ["group"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV 저장: {out}")


if __name__ == "__main__":
    main()
