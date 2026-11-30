# Stage 0 EXIF 회전 보정 테스트
# 1. 네 구역 색이 다른 가로 4:3 이미지를 메모리에서 만들어 Orientation 1~8 JPEG 로 저장 → preprocess_bytes 결과의 크기·픽셀 방향을 확인
#    → 기대 결과는 Pillow 를 쓰지 않고 numpy 로 EXIF 규칙대로 직접 돌려서 만듦 (같은 라이브러리로 정답을 만들지 않게)
# 2. 실행: backend 폴더에서 python -m pytest tests/test_stage0_rotation.py -q
import io
import logging

import numpy as np
import pytest
from PIL import Image, ImageOps

from app.pipeline import stage0_preprocess as s0
from app.pipeline.stage0_preprocess import preprocess_bytes, simulate_sns_recompression

# 테스트 이미지 설정
# 1. 가로 400 × 세로 300, 네 구역(왼위·오른위·왼아래·오른아래)에 서로 먼 색 → JPEG 손실이 있어도 구역 색을 구분할 수 있음
W, H = 400, 300
COLORS = np.array([[220, 30, 30], [30, 200, 30], [30, 30, 220], [230, 220, 40]], dtype=np.uint8)
TOLERANCE = 40  # JPEG 손실로 색이 조금 바뀌는 허용 범위
ORIENTATION_TAG = 0x0112


# 네 구역 색이 다른 장면 (세로, 가로, 3)
# 1. 왼위=빨강, 오른위=초록, 왼아래=파랑, 오른아래=노랑 → 돌아간 방향을 구역 색으로 알 수 있음
def _scene() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[: H // 2, : W // 2] = COLORS[0]
    img[: H // 2, W // 2 :] = COLORS[1]
    img[H // 2 :, : W // 2] = COLORS[2]
    img[H // 2 :, W // 2 :] = COLORS[3]
    return img


# EXIF Orientation 값대로 배열 돌리기 (EXIF 규격, numpy 만 사용)
# 1. 저장된 픽셀을 "바로 선" 모습으로 바꾸는 변환 → preprocess_bytes 결과가 이것과 같아야 함
def _expected(arr: np.ndarray, orientation: int) -> np.ndarray:
    ops = {
        1: lambda a: a,
        2: np.fliplr,                                   # 좌우 뒤집기
        3: lambda a: np.rot90(a, 2),                    # 180도
        4: np.flipud,                                   # 상하 뒤집기
        5: lambda a: a.transpose(1, 0, 2),              # 왼위-오른아래 대각선 기준 뒤집기
        6: lambda a: np.rot90(a, -1),                   # 시계 방향 90도
        7: lambda a: np.rot90(a, 2).transpose(1, 0, 2),  # 오른위-왼아래 대각선 기준 뒤집기
        8: lambda a: np.rot90(a, 1),                    # 반시계 방향 90도
    }
    return ops[orientation](arr)


# Orientation 태그를 넣은 JPEG 바이트
# 1. 픽셀은 그대로 두고 EXIF 의 방향 값만 바꿈 → 휴대폰이 세로 사진을 저장하는 방식과 같음
def _jpeg_with_orientation(arr: np.ndarray, orientation: int) -> bytes:
    img = Image.fromarray(arr)
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    return buf.getvalue()


# 네 구역 가운데 점의 색이 기대 배열과 같은지 확인
# 1. 경계에서 멀리 떨어진 1/4·3/4 지점만 봄 → JPEG 경계 번짐에 흔들리지 않음
def _assert_quadrants(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.shape == expected.shape
    h, w = expected.shape[:2]
    for y in (h // 4, 3 * h // 4):
        for x in (w // 4, 3 * w // 4):
            diff = np.abs(actual[y, x].astype(int) - expected[y, x].astype(int)).max()
            assert diff <= TOLERANCE, (y, x, actual[y, x], expected[y, x])


# 1. Orientation 1~8 → 5~8 은 가로·세로가 바뀌고, 픽셀 방향도 EXIF 규칙과 같음 / width·height = original_rgb 크기
@pytest.mark.parametrize("orientation", range(1, 9))
def test_orientation_applied(orientation):
    scene = _scene()
    pre = preprocess_bytes(_jpeg_with_orientation(scene, orientation))
    expected = _expected(scene, orientation)

    if orientation >= 5:
        assert pre.original_rgb.shape[:2] == (W, H)  # 세로가 됨
    else:
        assert pre.original_rgb.shape[:2] == (H, W)
    _assert_quadrants(pre.original_rgb, expected)
    assert (pre.height, pre.width) == pre.original_rgb.shape[:2]


# 2. exif_bytes 는 회전 전 원본 EXIF 그대로 (Stage 1 이 원본 정보를 봐야 함) / raw_bytes 도 그대로
def test_exif_bytes_and_raw_unchanged():
    raw = _jpeg_with_orientation(_scene(), 6)
    pre = preprocess_bytes(raw)
    with Image.open(io.BytesIO(raw)) as img:
        original_exif = img.info["exif"]
    assert pre.exif_bytes == original_exif
    assert pre.raw_bytes == raw
    exif = Image.Exif()
    exif.load(pre.exif_bytes)
    assert exif.get(ORIENTATION_TAG) == 6


# 3. SNS 재압축본도 바로 선 상태로 저장되고 방향 정보가 없음
def test_recompression_is_upright():
    scene = _scene()
    out = simulate_sns_recompression(_jpeg_with_orientation(scene, 6), scale=0.5, quality=75)
    with Image.open(io.BytesIO(out)) as img:
        assert img.getexif().get(ORIENTATION_TAG) is None
        arr = np.asarray(img.convert("RGB"))
    expected = _expected(scene, 6)[::2, ::2]  # 50% 축소
    _assert_quadrants(arr, expected)


# 4-1. 깨진 EXIF 가 들어간 JPEG → 예외 없음
def test_broken_exif_no_exception():
    buf = io.BytesIO()
    Image.fromarray(_scene()).save(buf, format="JPEG", quality=90, exif=b"Exif\x00\x00MM\x00\x2a\xff\xff\xff\xffgarbage")
    pre = preprocess_bytes(buf.getvalue())
    assert pre.original_rgb.shape == (H, W, 3)


# 4-2. 회전 함수가 예외를 내면 회전 없이 계속 + 경고 로그
def test_rotation_failure_falls_back(monkeypatch, caplog):
    def boom(img):
        raise ValueError("테스트용 EXIF 오류")

    monkeypatch.setattr(ImageOps, "exif_transpose", boom)
    with caplog.at_level(logging.WARNING, logger=s0.logger.name):
        pre = preprocess_bytes(_jpeg_with_orientation(_scene(), 6))
    assert pre.original_rgb.shape == (H, W, 3)  # 돌리지 않은 원래 크기
    assert any("EXIF 회전 보정 실패" in r.getMessage() for r in caplog.records)


# 4-3. EXIF 없는 PNG → 예외 없음, 픽셀 그대로
def test_png_without_exif():
    scene = _scene()
    buf = io.BytesIO()
    Image.fromarray(scene).save(buf, format="PNG")
    pre = preprocess_bytes(buf.getvalue())
    assert pre.exif_bytes is None
    assert np.array_equal(pre.original_rgb, scene)


# 5. 방향이 1 이거나 없으면 exif_transpose 를 부르지 않음 (불필요한 전체 사본 방지)
@pytest.mark.parametrize("orientation", [None, 1])
def test_no_transpose_when_upright(monkeypatch, orientation):
    def must_not_run(img):
        raise AssertionError("exif_transpose 가 불리면 안 됨")

    monkeypatch.setattr(ImageOps, "exif_transpose", must_not_run)
    scene = _scene()
    if orientation is None:
        buf = io.BytesIO()
        Image.fromarray(scene).save(buf, format="JPEG", quality=95)
        raw = buf.getvalue()
    else:
        raw = _jpeg_with_orientation(scene, orientation)
    pre = preprocess_bytes(raw)
    assert pre.original_rgb.shape == (H, W, 3)
