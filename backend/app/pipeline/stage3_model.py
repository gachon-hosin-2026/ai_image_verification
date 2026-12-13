# Stage 3 — 딥러닝 추론 + 히트맵 코드 (내역서 "딥러닝 시각 패턴 분석" 줄)
# 1. 원본을 학습 때와 똑같이 줄이고 잘라서(짧은 변 288 → 가운데 256 → 224) ONNX 모델에 넣고 "실사일 확률"을 구함
# 2. 모델의 조각별 실사 확률(patch_map)로 "AI 패턴이 보인 곳" 히트맵을 원본 위에 겹쳐 저장함
# 3. 모델은 서버 시작 때 load_model() 로 한 번만 불러옴. 요청마다 불러오면 매우 느려짐
# 4. 모델 파일은 ml/scripts/06_export_onnx.py 로 만든 detector.onnx (backend/models/, Git 에는 안 올림)
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.pipeline.stage0_preprocess import IMAGENET_MEAN, IMAGENET_STD

logger = logging.getLogger(__name__)

# ── 입력 설정 (학습 코드와 반드시 같아야 함. 다르면 확률이 학습 때와 달라짐) ──────────────
# 학습 데이터(ml/scripts/00_prepare_debias.py)는 실사·AI 모두 짧은 변을 256~320 으로 줄인 뒤 아래 2~3 을 거침
# 1. 짧은 변이 288(학습 범위 256~320 의 가운데)보다 크면 288 로 축소 (LANCZOS) — 폰 사진처럼 큰 사진도 전체의 89% 를 봄
#    짧은 변이 256 보다 작으면 256 으로 확대 (BICUBIC, ml/scripts/02_normalize.py 와 같음)
# 2. 가운데 256×256 자르기 (02_normalize --size 256) → 224 로 BICUBIC 리사이즈 (ml/backbones.py load_image)
# 3. 그다음 ImageNet 평균/표준편차 정규화 (CLIP 정규화로 바꾸는 건 ONNX 안에서 함)
# Stage 0 의 model_tensor(원본 전체를 224 로 축소)는 학습 방식과 달라서 쓰지 않음
# 예전 규칙(원본 가운데 256 을 그대로 자름)은 exp002 까지의 모델용. exp004 부터(현재 exp013) 는 이 규칙
RESIZE_SHORT = 288
CROP_SIZE = 256
INPUT_SIZE = 224

# ── 내역서 점수 (높을수록 실사 방향: AI 의심이면 음수, 특이점 없으면 0) ────────────────
# 1. 실사 확률 구간은 최종 등급 경계(80 / 55 / 30)와 같은 기준으로 나눔
# 2. 최종 점수는 Stage 4 가 정하고, 여기 delta 는 내역서 설명용 (팀 통합 가이드 7장: 담당자 제안값)
DL_TIERS: tuple[tuple[float, int, str], ...] = (
    (0.80, 0, "실사 사진의 시각 패턴과 일치 (AI 생성 흔적 거의 없음)"),
    (0.55, -10, "약한 AI 생성 패턴 감지 (압축·편집 영향일 수 있음)"),
    (0.30, -25, "AI 생성 이미지에서 자주 보이는 시각 패턴 감지"),
    (0.00, -40, "AI 생성 이미지 특유의 시각 패턴이 강하게 감지됨"),
)

HEATMAP_MAX_SIDE = 1024   # 히트맵 이미지 긴 변 (표시용이라 줄여서 저장)
HEATMAP_ALPHA = 0.45      # 히트맵 진하기
OUTSIDE_DIM = 0.45        # 모델이 안 본 바깥 영역 어둡게


# Stage 3 결과 (딥러닝 실사 확률 + 점수 근거 한 줄)
@dataclass
class ModelResult:
    dl_human_prob: float     # 0~1, 높을수록 실사
    dl_delta: int            # breakdown 점수
    dl_detail: str           # 한국어 설명
    gradcam_image_path: Path


# 모델 불러오기
# 1. HF Spaces 무료 티어는 CPU 만 있으므로 CPUExecutionProvider 사용
# 2. 파일이 없으면 FileNotFoundError → main.py 가 잡아서 서버는 켜고 분석만 503
# 3. 입력 1개 + 출력 p_real 이 있는지 확인. patch_map 은 있으면 히트맵에 씀 (없어도 동작)
def load_model(model_path: Path) -> Any:
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"딥러닝 모델 파일이 없습니다: {model_path}")

    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    outputs = [o.name for o in session.get_outputs()]
    if len(session.get_inputs()) != 1 or "p_real" not in outputs:
        raise ValueError(f"모델 형식이 다릅니다 (입력 1개 + 출력 p_real 필요). 출력: {outputs}")
    if "patch_map" not in outputs:
        logger.warning("모델에 patch_map 출력이 없어 히트맵 없이 동작합니다. 06_export_onnx.py 로 다시 내보내세요.")
    logger.info("딥러닝 모델 로드: %s (출력 %s)", model_path.name, outputs)
    return session


# 딥러닝 모델 지문 (메타 분류기가 학습 때와 같은 모델과 짝인지 확인용)
# 1. 정해 둔 입력 3개(0, 줄무늬, 고정 난수)를 넣은 출력(p_real, patch_map 평균) 6개 값
#    → 모델 가중치가 바뀌면(예: exp013 → exp023) 값이 달라짐. 같은 파일이면 CPU·GPU 차이 1e-4 안쪽
# 2. 메타 분류기는 dl_human_prob 분포에 맞춰 학습돼서, 다른 딥러닝 모델과 쓰면 점수가 엉뚱해짐 (main.py 가 비교)
FINGERPRINT_TOL = 1e-3


def fingerprint(session: Any) -> list[float]:
    h = w = INPUT_SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    stripes = np.sin(xx / 7.0) * np.cos(yy / 11.0)
    inputs = [
        np.zeros((1, 3, h, w), np.float32),
        np.broadcast_to(stripes, (1, 3, h, w)).astype(np.float32),
        np.random.default_rng(0).normal(0, 0.5, (1, 3, h, w)).astype(np.float32),
    ]
    names = [o.name for o in session.get_outputs()]
    values: list[float] = []
    for x in inputs:
        out = dict(zip(names, session.run(None, {session.get_inputs()[0].name: x})))
        values.append(round(float(np.asarray(out["p_real"]).reshape(-1)[0]), 6))
        pm = out.get("patch_map")
        values.append(round(float(np.asarray(pm).mean()), 6) if pm is not None else 0.0)
    return values


# 두 지문이 같은 모델인지
def same_fingerprint(a: list[float], b: list[float]) -> bool:
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= FINGERPRINT_TOL for x, y in zip(a, b))


# 추론 + 히트맵 저장
# 1. 원본 → 학습과 같은 입력 텐서 → ONNX → p_real, patch_map
# 2. p_real → 내역서 delta·설명 (DL_TIERS)
# 3. 히트맵은 실패해도 분석은 계속 (원본만 저장하고 경고 로그)
# 4. model_tensor 는 Stage 0 계약상 받지만, 원본을 쓸 수 없을 때만 대신 씀
def run_model(
    session: Any,
    model_tensor: np.ndarray,
    original_rgb: np.ndarray,
    gradcam_out_path: Path,
) -> ModelResult:
    x, box = prepare_input(original_rgb)
    if x is None:
        x = np.asarray(model_tensor, dtype=np.float32)

    names = [o.name for o in session.get_outputs()]
    results = session.run(None, {session.get_inputs()[0].name: x})
    out = dict(zip(names, results))
    p_real = _clip01(np.asarray(out["p_real"]).reshape(-1)[0])
    patch_map = out.get("patch_map")

    delta, detail = dl_verdict(p_real)
    gradcam_out_path = Path(gradcam_out_path)
    try:
        write_heatmap(original_rgb, None if patch_map is None else np.asarray(patch_map)[0], box, gradcam_out_path)
    except Exception:  # 히트맵은 표시용이라 실패해도 점수 계산은 계속
        logger.warning("히트맵 저장 실패 → 원본만 저장", exc_info=True)
        _save_plain(original_rgb, gradcam_out_path)

    return ModelResult(
        dl_human_prob=round(p_real, 4),
        dl_delta=delta,
        dl_detail=f"{detail} · 실사 확률 {p_real * 100:.0f}%",
        gradcam_image_path=gradcam_out_path,
    )


# 원본 → 모델 입력 (1, 3, 224, 224) + 모델이 본 영역 (left, top, right, bottom, 원본 좌표)
# 1. 짧은 변이 288 보다 크면 288 로 축소 (LANCZOS), 256 보다 작으면 256 으로 확대 (BICUBIC)
# 2. 가운데 256×256 자르기 → 224 로 BICUBIC 리사이즈 → 0~1 → ImageNet 정규화
# 3. 원본이 이상하면 (None, None)
def prepare_input(original_rgb: np.ndarray) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
    arr = np.asarray(original_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or min(arr.shape[:2]) < 1:
        return None, None
    img = Image.fromarray(arr.astype(np.uint8, copy=False), "RGB")
    w0, h0 = img.size
    scale = 1.0
    if min(w0, h0) > RESIZE_SHORT:
        scale = RESIZE_SHORT / min(w0, h0)
        img = img.resize((max(1, round(w0 * scale)), max(1, round(h0 * scale))), Image.LANCZOS)
    elif min(w0, h0) < CROP_SIZE:
        scale = CROP_SIZE / min(w0, h0)
        img = img.resize((max(CROP_SIZE, round(w0 * scale)), max(CROP_SIZE, round(h0 * scale))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - CROP_SIZE) // 2, (h - CROP_SIZE) // 2
    crop = img.crop((left, top, left + CROP_SIZE, top + CROP_SIZE)).resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)

    x = np.asarray(crop, dtype=np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = x.transpose(2, 0, 1)[None].astype(np.float32)

    # 줄이거나 키웠다면 원본 좌표로 되돌림 (히트맵 위치용)
    box = (
        int(left / scale), int(top / scale),
        min(w0, int(math.ceil((left + CROP_SIZE) / scale))), min(h0, int(math.ceil((top + CROP_SIZE) / scale))),
    )
    return x, box


# 실사 확률 → (내역서 delta, 설명)
def dl_verdict(p_real: float) -> tuple[int, str]:
    p = _clip01(p_real)
    for threshold, delta, detail in DL_TIERS:
        if p >= threshold:
            return delta, detail
    return DL_TIERS[-1][1], DL_TIERS[-1][2]


# 히트맵 이미지 저장
# 1. 원본을 긴 변 1024 이하로 줄임 (표시용)
# 2. 모델이 본 영역(가운데 정사각형, 큰 사진은 짧은 변의 약 89%) 밖은 어둡게, 안에는 "AI 패턴 정도" = 1 - 조각별 실사 확률 을 색으로 겹침
#    (빨강 = AI 패턴이 강하게 보인 곳, 파랑 = 실사 패턴) · 색 기준은 0~1 고정이라 실사 사진은 대부분 파랗게 나옴
# 3. patch_map 이 없으면 영역 표시만 하고 "NO HEATMAP" 글자를 넣음
def write_heatmap(
    original_rgb: np.ndarray,
    patch_map: np.ndarray | None,
    box: tuple[int, int, int, int] | None,
    out: Path,
) -> None:
    base = _display_bgr(original_rgb)
    h0, w0 = np.asarray(original_rgb).shape[:2]
    s = base.shape[1] / w0
    if box is None:
        box = (0, 0, w0, h0)
    l, t, r, b = (int(round(v * s)) for v in box)
    r, b = max(r, l + 1), max(b, t + 1)

    shown = (base.astype(np.float32) * OUTSIDE_DIM).astype(np.uint8)
    region = base[t:b, l:r]
    if patch_map is not None and np.asarray(patch_map).ndim == 2:
        ai = 1.0 - np.clip(np.nan_to_num(np.asarray(patch_map, dtype=np.float32), nan=0.5), 0.0, 1.0)
        heat = cv2.resize(ai, (r - l, b - t), interpolation=cv2.INTER_CUBIC)
        heat_u8 = (np.clip(heat, 0.0, 1.0) * 255).astype(np.uint8)
        color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        region = cv2.addWeighted(region, 1 - HEATMAP_ALPHA, color, HEATMAP_ALPHA, 0)
    shown[t:b, l:r] = region
    cv2.rectangle(shown, (l, t), (r - 1, b - 1), (255, 255, 255), 2)
    if patch_map is None:
        cv2.putText(shown, "NO HEATMAP", (l + 8, t + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    out.parent.mkdir(parents=True, exist_ok=True)
    imwrite(out, shown)


# 이미지 저장 (cv2.imwrite 대신)
# 1. Windows 에서 cv2.imwrite 는 경로에 한글이 있으면 저장하지 못하고 False 만 돌려줌 (예: 바탕화면\학교생활\...)
# 2. 메모리에서 인코딩(imencode)한 뒤 Path.write_bytes 로 저장 → 경로 글자와 상관없이 저장됨
def imwrite(out: Path, img: np.ndarray) -> None:
    out = Path(out)
    ok, buf = cv2.imencode(out.suffix or ".png", img)
    if not ok:
        raise OSError(f"이미지 인코딩 실패: {out}")
    out.write_bytes(buf.tobytes())


# 히트맵을 못 만들 때 원본을 대신 저장 (화면에 빈칸이 생기지 않게)
def _save_plain(original_rgb: np.ndarray, out: Path) -> None:
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        imwrite(out, _display_bgr(original_rgb))
    except Exception:
        logger.warning("원본 저장도 실패: %s", out, exc_info=True)


# 원본 RGB → 표시용 BGR (긴 변 HEATMAP_MAX_SIDE 이하)
def _display_bgr(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb).astype(np.uint8, copy=False)
    h, w = arr.shape[:2]
    s = min(1.0, HEATMAP_MAX_SIDE / max(h, w))
    if s < 1.0:
        arr = cv2.resize(arr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


# 확률 값을 0~1 로 맞춤 (NaN·무한대면 0.5)
def _clip01(x: Any) -> float:
    x = float(x)
    if not math.isfinite(x):
        return 0.5
    return min(max(x, 0.0), 1.0)
