# DCT 이중 압축 흔적(DQ) 지도 테스트
# 1. numpy·Pillow 로 메모리에서 합성 사진을 만들어(무작위는 시드 고정) ela_dq.dq_z 를 직접 부름
#    → "q75 로 저장된 사진에 압축 안 한 다른 사진 조각을 붙이고 q92 로 저장" 하면 붙인 블록 z 가 높아야 함
# 2. 실행: backend 폴더에서 python -m pytest tests/test_ela_dq.py -q
import io

import cv2
import numpy as np
import pytest
from PIL import Image

from app.pipeline import ela_dq
from app.pipeline.ela_dq import DQ_Z_MAX, dq_z
from app.pipeline.ela_ghost import GHOST_BLOCK

# 결합 칠하기 기준 (정할 것 1 결정: z ≥ 4 · 8방향 8블록 덩어리)
# 1. DQ 단독 테스트에서 "칠할 덩어리 없음" 을 확인할 때 씀
Z_LOW = 4.0
MIN_REGION = 8


# z ≥ Z_LOW 인 블록이 8방향으로 MIN_REGION 개 이상 이어진 덩어리가 있는지
def _has_region(z: np.ndarray) -> bool:
    hot = (z >= Z_LOW).astype(np.uint8)
    if not hot.any():
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
    return bool((stats[1:, cv2.CC_STAT_AREA] >= MIN_REGION).any())


# 사진 같은 텍스처 만들기
# 1. 부드러운 무늬(sin·cos) + 블러한 노이즈 → test_ela_ghost 의 _texture 와 같은 방식
def _texture(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(0, 60, (h, w, 3)).astype(np.float32), (0, 0), 1.2)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (128 + 60 * np.sin(xx / 37.0) * np.cos(yy / 23.0))[..., None]
    return np.clip(base + noise, 0, 255).astype(np.uint8)


# 배열 → JPEG 바이트 (메모리에서만)
def _jpeg(arr: np.ndarray, quality: int, **kwargs) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality, **kwargs)
    return buf.getvalue()


# JPEG 바이트 → RGB 배열
def _decode(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as img:
        return np.array(img.convert("RGB"))


# 편집 사진 만들기: q75 로 저장된 사진 + 압축 안 한 다른 텍스처 조각(16 배수 정렬) → 전체 q92 저장
# 1. 바탕은 q75 → q92 두 번 양자화, 조각은 q92 한 번 → 조각만 주기 무늬가 없음
# 2. 돌려주는 mask = 붙인 16×16 블록 위치
def _spliced(seed: int, size: int = 384, top: int = 128, side: int = 128) -> tuple[bytes, np.ndarray]:
    host = _decode(_jpeg(_texture(size, size, seed), 75))
    donor = _texture(size, size, seed + 100)
    host[top:top + side, top:top + side] = donor[top:top + side, top:top + side]
    mask = np.zeros((size // GHOST_BLOCK, size // GHOST_BLOCK), dtype=bool)
    b0, b1 = top // GHOST_BLOCK, (top + side) // GHOST_BLOCK
    mask[b0:b1, b0:b1] = True
    return _jpeg(host, 92), mask


# 1. 붙인 조각 블록 평균 z 가 나머지보다 뚜렷이 높음 (결합 칠하기 기준을 넘고, 나머지 평균보다 5 이상 큼)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_spliced_region_scores_higher(seed):
    raw, mask = _spliced(seed)
    z = dq_z(raw)
    assert z is not None
    assert z.shape == mask.shape
    assert z[mask].mean() >= Z_LOW
    assert _has_region(z)
    assert z[mask].mean() > z[~mask].mean() + 5


# 2. q92 로 한 번만 저장 → 흔적 없음(None) 이거나, 결합 기준(z ≥ 4·8블록 덩어리)으로 칠할 덩어리 없음
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_single_save_nothing_to_paint(seed):
    z = dq_z(_jpeg(_texture(384, 384, seed), 92))
    if z is not None:
        assert not _has_region(z)


# 3. 출력 크기 = (h//16, w//16) (16 배수 아닌 크기·세로 사진 포함), float32·유한값·0~DQ_Z_MAX
@pytest.mark.parametrize("h,w", [(384, 384), (260, 390), (391, 263)])
def test_output_shape_and_range(h, w):
    host = _decode(_jpeg(_texture(h, w, 5), 75))
    host[64:160, 32:128] = _texture(h, w, 6)[64:160, 32:128]
    z = dq_z(_jpeg(host, 92))
    assert z is not None
    assert z.shape == (h // GHOST_BLOCK, w // GHOST_BLOCK)
    assert z.dtype == np.float32
    assert np.isfinite(z).all()
    assert z.min() >= 0.0 and z.max() <= DQ_Z_MAX


# 흑백(L) JPEG 도 밝기 그대로 씀
def test_grayscale_jpeg_supported():
    host = _decode(_jpeg(_texture(384, 384, 7), 75))
    host[128:256, 128:256] = _texture(384, 384, 8)[128:256, 128:256]
    gray = cv2.cvtColor(host, cv2.COLOR_RGB2GRAY)
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, format="JPEG", quality=92)
    z = dq_z(buf.getvalue())
    assert z is not None
    assert z[8:16, 8:16].mean() > z.mean()


# PNG·CMYK JPEG 바이트
def _png() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_texture(256, 256, 9)).save(buf, format="PNG")
    return buf.getvalue()


def _cmyk_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_texture(256, 256, 10)).convert("CMYK").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


# 4. 계산하지 않는 입력 → None, 예외 없음
#    PNG / CMYK JPEG / 짧은 변 < 64 / 빈 바이트 / 잘린 JPEG / JPEG 머리만 / 아무 바이트
@pytest.mark.parametrize("make", [
    _png,
    _cmyk_jpeg,
    lambda: _jpeg(_texture(63, 400, 11), 90),
    lambda: b"",
    lambda: _jpeg(_texture(256, 256, 12), 90)[:2000],
    lambda: b"\xff\xd8\xff",
    lambda: b"not an image at all",
])
def test_skipped_inputs_return_none(make):
    assert dq_z(make()) is None


# 5. 내부에서 예외가 나도 밖으로 안 던짐 → 경고 로그 + None
def test_internal_error_is_caught(monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise RuntimeError("일부러 낸 오류")

    monkeypatch.setattr(ela_dq, "_block_scores", boom)
    raw, _ = _spliced(0)
    with caplog.at_level("WARNING", logger=ela_dq.logger.name):
        assert dq_z(raw) is None
    assert any("DQ 지도 계산 실패" in rec.getMessage() for rec in caplog.records)


# 6. 조각 나눠 계산해도 한 번에 계산한 것과 같음 (조각 크기를 작게 바꿔 비교)
def test_chunking_matches_single_pass(monkeypatch):
    raw, _ = _spliced(1)
    whole = dq_z(raw)
    monkeypatch.setattr(ela_dq, "_DQ_ROW_CHUNK", 3)
    chunked = dq_z(raw)
    assert whole is not None and chunked is not None
    np.testing.assert_array_equal(whole, chunked)


# 7. DCT 행렬이 정규직교 (C·Cᵀ = I) → 계수 크기가 양자화 표와 같은 눈금
def test_dct_matrix_orthonormal():
    np.testing.assert_allclose(ela_dq._C8 @ ela_dq._C8.T, np.eye(8), atol=1e-6)


# 8. 이중 양자화 모델 n(k) 는 평균이 1 근처, q1 = q2 의 배수 관계면 주기 무늬(0 칸)가 생김
def test_n_table_shape_and_mean():
    n = ela_dq._n_table(10, 4.0)
    assert n.shape == (2 * ela_dq.DQ_K_MAX + 1,)
    assert abs(n.mean() - 1.0) < 0.05
    assert (n == 0).any()
