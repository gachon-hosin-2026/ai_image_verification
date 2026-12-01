# ELA 의심 영역 지도(JPEG ghost) 계산 테스트
# 1. numpy·Pillow 로 메모리에서 합성 사진을 만들어(무작위는 시드 고정) ela_ghost 함수를 직접 부름
#    → "q70 으로 압축한 조각을 붙이고 q92 로 저장" 하면 붙인 블록 점수가 높아야 함
# 2. 실행: backend 폴더에서 python -m pytest tests/test_ela_ghost.py -q
import io

import cv2
import numpy as np
import pytest
from PIL import Image

from app.pipeline.ela_ghost import (
    GHOST_ALPHA_MAX,
    GHOST_BLOCK,
    GHOST_Z_HIGH,
    GHOST_Z_LOW,
    GHOST_Z_MAX,
    blend_overlay,
    ghost_alpha,
    ghost_map,
)


# 사진 같은 텍스처 만들기
# 1. 부드러운 무늬(sin·cos) + 블러한 노이즈 → test_stage2_ela 의 _texture 와 같은 방식
def _texture(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(0, 60, (h, w, 3)).astype(np.float32), (0, 0), 1.2)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (128 + 60 * np.sin(xx / 37.0) * np.cos(yy / 23.0))[..., None]
    return np.clip(base + noise, 0, 255).astype(np.uint8)


# JPEG 으로 한 번 저장했다가 다시 읽은 배열 (메모리에서만)
def _roundtrip(arr: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


# 편집 사진 만들기: q70 으로 압축된 조각(16 배수 정렬)을 붙인 뒤 전체를 q92 로 저장
# 1. 돌려주는 mask = 붙인 블록 위치 (블록 단위)
def _spliced(seed: int, size: int = 384, top: int = 128, side: int = 128) -> tuple[np.ndarray, np.ndarray]:
    img = _texture(size, size, seed)
    low = _roundtrip(img, 70)
    edited = img.copy()
    edited[top:top + side, top:top + side] = low[top:top + side, top:top + side]
    mask = np.zeros((size // GHOST_BLOCK, size // GHOST_BLOCK), dtype=bool)
    b0, b1 = top // GHOST_BLOCK, (top + side) // GHOST_BLOCK
    mask[b0:b1, b0:b1] = True
    return _roundtrip(edited, 92), mask


# 1. 붙인 영역 점수가 나머지보다 확실히 높음 (표시 기준 Z_LOW 를 넘고, 나머지 평균보다 3 이상 큼)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_spliced_region_scores_higher(seed):
    stored, mask = _spliced(seed)
    score = ghost_map(stored, is_jpeg=True)
    assert score is not None
    assert score[mask].mean() >= GHOST_Z_LOW
    assert score[mask].mean() > score[~mask].mean() + 3
    assert (score[mask] >= GHOST_Z_LOW).mean() > 0.8  # 붙인 블록 대부분이 화면에 칠해짐


# 2. 편집 없는 사진은 극단값(z ≥ Z_HIGH)이 적음 → 깨끗한 사진이 빨갛게 칠해지지 않음
@pytest.mark.parametrize("seed,quality", [(10, 92), (11, 85), (12, 75)])
def test_clean_photo_few_extremes(seed, quality):
    score = ghost_map(_roundtrip(_texture(384, 512, seed), quality), is_jpeg=True)
    assert score is not None
    assert (score >= GHOST_Z_HIGH).mean() < 0.02


# 3. 계산하지 않는 입력 → None (예외 없음)
@pytest.mark.parametrize(
    "arr,is_jpeg",
    [
        (np.full((256, 256, 3), 128, np.uint8), True),              # 단색
        (np.zeros((256, 256, 3), np.uint8), True),                  # 검은 단색
        (np.random.default_rng(0).integers(0, 256, (63, 300, 3), dtype=np.uint8), True),  # 짧은 변 63
        (np.zeros((1, 1, 3), np.uint8), True),                      # 1px
        (np.zeros((0, 0, 3), np.uint8), True),                      # 0 크기
        (np.zeros((128, 128), np.uint8), True),                     # 흑백 2차원
        (np.zeros((128, 128, 4), np.uint8), True),                  # RGBA
        (np.zeros((128, 128, 3), np.float32), True),                # float
        (_texture(128, 128, 3), False),                             # JPEG 아님 (PNG·WebP)
        ("not an array", True),                                     # 배열 아님
    ],
)
def test_skipped_inputs_return_none(arr, is_jpeg):
    assert ghost_map(arr, is_jpeg=is_jpeg) is None


# 4. 출력 모양·값: (H//16, W//16) float32, 전부 유한, 0~Z_MAX (16 배수가 아닌 크기 포함)
@pytest.mark.parametrize("h,w", [(200, 300), (64, 64), (333, 517)])
def test_output_shape_and_range(h, w):
    score = ghost_map(_roundtrip(_texture(h, w, 4), 90), is_jpeg=True)
    assert score is not None
    assert score.shape == (h // GHOST_BLOCK, w // GHOST_BLOCK)
    assert score.dtype == np.float32
    assert np.isfinite(score).all()
    assert score.min() >= 0 and score.max() <= GHOST_Z_MAX


# 5. 극단 입력(최대 대비 노이즈·흑백 줄무늬·거의 평평한 사진)도 예외 없이 유한값
@pytest.mark.parametrize(
    "arr",
    [
        np.random.default_rng(5).integers(0, 256, (256, 256, 3), dtype=np.uint8),
        np.tile(np.array([0, 255], np.uint8).repeat(8), (256, 16))[..., None].repeat(3, axis=2),
        np.full((256, 256, 3), 128, np.uint8) + np.eye(256, dtype=np.uint8)[..., None],  # 대각선 한 줄만 다름
    ],
)
def test_extreme_inputs_finite(arr):
    score = ghost_map(arr, is_jpeg=True)
    assert score is not None
    assert np.isfinite(score).all()
    assert score.min() >= 0 and score.max() <= GHOST_Z_MAX


# 6. ghost_alpha: 크기 (h, w), Z_LOW 이하 0 / Z_HIGH 이상 최대, 16 배수 밖 가장자리 0
def test_alpha_levels_and_edges():
    score = np.array([[0.0, GHOST_Z_LOW, GHOST_Z_HIGH, GHOST_Z_MAX]], dtype=np.float32)
    alpha = ghost_alpha(score, 20, 70)  # 블록 1×4 = 16×64 픽셀 + 가장자리
    assert alpha.shape == (20, 70) and alpha.dtype == np.uint8
    top = round(GHOST_ALPHA_MAX * 255)
    assert alpha[0, 0] == 0 and alpha[0, 16] == 0
    assert alpha[0, 32] == top and alpha[0, 48] == top
    assert (alpha[16:, :] == 0).all() and (alpha[:, 64:] == 0).all()


# 7. blend_overlay: 원본과 같은 크기, 불투명도 0 인 곳은 원본 픽셀 그대로, 칠한 곳은 빨강이 늘어남
def test_blend_keeps_unmarked_pixels():
    rgb = _texture(600, 130, 6)  # 512행 조각 경계를 넘는 크기
    score = np.zeros((600 // GHOST_BLOCK, 130 // GHOST_BLOCK), np.float32)
    score[2:4, 1:3] = GHOST_Z_MAX
    alpha = ghost_alpha(score, *rgb.shape[:2])
    out = blend_overlay(rgb, alpha)
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert np.array_equal(out[alpha == 0], rgb[alpha == 0])
    marked = alpha > 0
    assert out[marked][:, 0].astype(int).mean() > rgb[marked][:, 0].astype(int).mean()


# 8. blend_overlay: 크기가 다르면 예외 (부르는 쪽이 잡아서 이미지 없음 처리)
def test_blend_shape_mismatch_raises():
    with pytest.raises(ValueError):
        blend_overlay(np.zeros((32, 32, 3), np.uint8), np.zeros((16, 32), np.uint8))
