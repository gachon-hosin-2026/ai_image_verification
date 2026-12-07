# ml 스크립트들이 같이 쓰는 함수
# 1. 라벨 규칙, 세트 이름, manifest(이미지 목록 CSV) 읽기/쓰기, 설정 파일 읽기, 시드 고정
# 2. 모든 스크립트가 여기 값을 쓰기 때문에, 라벨이나 세트 규칙은 이 파일에서만 바꿈
from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ML_DIR = Path(__file__).resolve().parent

# 라벨 (backend stage4 와 같은 규칙: 클래스 1 = 실사)
LABEL_REAL = 1
LABEL_AI = 0

# 세트 이름
SPLIT_TRAIN = "A"   # 헤드 학습
SPLIT_META = "B"    # 메타 분류기·확률 보정·등급 경계
SPLIT_TEST = "C"    # 최종 테스트 (학습 금지)
SPLIT_UNSEEN = "D"  # 학습에 안 쓴 생성기

MANIFEST_FIELDS = ["path", "label", "source", "generator", "group_id", "split", "variant"]


# group_id 로 세트를 정함
# 1. 해시 값으로 나누기 때문에 다시 실행해도 같은 결과
# 2. 같은 group_id(같은 원본에서 나온 변형들)는 항상 같은 세트
def assign_split(group_id: str, ratios: tuple[float, float, float] = (0.6, 0.2, 0.2), seed: int = 42) -> str:
    h = hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest()
    x = int(h[:8], 16) / 0xFFFFFFFF
    if x < ratios[0]:
        return SPLIT_TRAIN
    if x < ratios[0] + ratios[1]:
        return SPLIT_META
    return SPLIT_TEST


# manifest CSV 읽기
def read_manifest(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# manifest CSV 저장 (MANIFEST_FIELDS 열만)
def write_manifest(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# manifest 의 상대 경로를 실제 경로로 (ml/ 기준)
def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ML_DIR / p


# 실제 경로 → ml/ 기준 상대 경로 (manifest 에 저장용)
def rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ML_DIR).as_posix()
    except ValueError:
        return p.as_posix()


# 실험 설정 yaml 읽기 (name 이 없으면 파일 이름)
def load_config(path: str | Path) -> dict[str, Any]:
    with open(resolve(path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("name", Path(path).stem)
    return cfg


# 무작위 시드 고정 (random, numpy, torch)
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


# 실험 결과 폴더 (ml/artifacts/<실험 이름>)
def artifacts_dir(cfg: dict[str, Any]) -> Path:
    d = ML_DIR / "artifacts" / cfg["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


# 피처 캐시 위치: 백본·입력 방식이 같으면 다른 실험도 같은 파일을 재사용
def feature_cache_path(cfg: dict[str, Any]) -> Path:
    key = f"{cfg.get('backbone_lib', 'timm')}-{cfg['backbone']}__{cfg.get('input_mode', 'resize')}{cfg.get('image_size', 224)}"
    if cfg.get("clip_layers"):  # CLIP 중간층 특징을 같이 쓰면 피처가 달라지므로 캐시를 따로 둠 (exp010)
        key += "__L" + "-".join(str(i) for i in cfg["clip_layers"])
    key = key.replace("/", "_").replace(":", "_")
    d = ML_DIR / "artifacts" / "features"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.npz"


# JPEG 품질 추정 (압축 편향 맞추기용)
# 1. JPEG 파일 안의 양자화 표(밝기)를 Pillow 가 품질 1~100 으로 만드는 표와 비교해서 가장 가까운 품질을 고름
# 2. Pillow 로 직접 만든 표와 비교하므로 표 순서(지그재그 등)를 신경 쓸 필요 없음
# 3. 표준(libjpeg) 표가 아닌 카메라·앱 JPEG 은 딱 맞지 않음 → 오차가 크면 None (품질 모름)
# 4. JPEG 이 아니면 None
_IJG_TABLES: dict[int, np.ndarray] = {}


# Pillow 품질 1~100 의 밝기 양자화 표 (처음 한 번만 만듦)
def _ijg_tables() -> dict[int, np.ndarray]:
    if not _IJG_TABLES:
        import io

        from PIL import Image

        tiny = Image.new("RGB", (16, 16))
        for q in range(1, 101):
            buf = io.BytesIO()
            tiny.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            with Image.open(buf) as j:
                _IJG_TABLES[q] = np.array(j.quantization[0], dtype=np.float32)
    return _IJG_TABLES


# 양자화 표가 가장 가까운 품질을 고름 (오차가 크면 None)
def jpeg_quality(img) -> int | None:
    tables = getattr(img, "quantization", None)
    if getattr(img, "format", None) != "JPEG" or not tables or 0 not in tables:
        return None
    lum = np.array(tables[0], dtype=np.float32)
    if lum.shape != (64,):
        return None
    best_q, best_err = None, float("inf")
    for q, ref in _ijg_tables().items():
        err = float(np.abs(lum - ref).mean())
        if err < best_err:
            best_q, best_err = q, err
    return best_q if best_err <= 1.0 else None


# EXIF 방향대로 사진 바로 세우기 (backend Stage 0 의 _apply_exif_rotation 과 같은 규칙)
# 1. 폰으로 세로로 찍은 사진은 픽셀은 가로로 저장되고 EXIF 에 "돌려서 보여 줘" 값(2~8)만 있음
# 2. 서버(Stage 3)는 바로 세운 사진으로 판정하므로, 학습도 바로 세운 사진으로 해야 같아짐
# 3. 방향 값이 없거나 1 이면 그대로, EXIF 가 깨졌으면 회전 없이 그대로
def exif_upright(img):
    from PIL import ImageOps

    try:
        if int(img.getexif().get(0x0112, 1)) not in range(2, 9):
            return img
        return ImageOps.exif_transpose(img)
    except Exception:
        return img


# 피처 캐시 읽기 → {이미지 경로: 피처 벡터}
def load_feature_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=False)
    return dict(zip(z["paths"].tolist(), z["feats"]))
