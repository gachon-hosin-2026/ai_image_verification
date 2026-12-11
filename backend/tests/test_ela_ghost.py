# ELA 의심 영역 지도(JPEG ghost) 계산 테스트
# 1. numpy·Pillow 로 메모리에서 합성 사진을 만들어(무작위는 시드 고정) ela_ghost 함수를 직접 부름
#    → "q70 으로 압축한 조각을 붙이고 q92 로 저장" 하면 붙인 블록 점수가 높아야 함
# 2. 실행: backend 폴더에서 python -m pytest tests/test_ela_ghost.py -q
import io
import logging

import cv2
import numpy as np
import pytest
from PIL import Image

from app.pipeline import stage2_forensics as s2
from app.pipeline.ela_ghost import (
    GHOST_ALPHA_MAX,
    GHOST_ALPHA_MIN,
    GHOST_BLOCK,
    GHOST_MAX_PIXELS,
    GHOST_MIN_REGION,
    GHOST_Z_HIGH,
    GHOST_Z_LOW,
    GHOST_Z_MAX,
    blend_overlay,
    ghost_alpha,
    ghost_map,
    too_large,
)
from app.pipeline.stage0_preprocess import preprocess_bytes

# EXIF 방향 태그 번호
# 1. 테스트 JPEG 에 방향(1~8)을 넣을 때 씀 → Stage 0 이 이 값대로 돌린 original_rgb 를 만듦
TAG_ORIENTATION = 0x0112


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


# 6. ghost_alpha: 크기 (h, w), 칠하는 덩어리는 Z_LOW 에서 최소 불투명도 · Z_HIGH 이상 최대, 16 배수 밖 가장자리 0
def test_alpha_levels_and_edges():
    score = np.zeros((2, 6), dtype=np.float32)  # 블록 2×6 = 32×96 픽셀 + 가장자리
    score[:, 0] = 2.9                            # Z_LOW 바로 아래 → 덩어리에서 빠짐
    score[:, 1] = GHOST_Z_LOW                    # 2×5 = 10블록 덩어리 (열 1~5)
    score[:, 2] = (GHOST_Z_LOW + GHOST_Z_HIGH) / 2
    score[:, 3] = GHOST_Z_HIGH
    score[:, 4:] = GHOST_Z_MAX
    alpha = ghost_alpha(score, 40, 100)
    assert alpha.shape == (40, 100) and alpha.dtype == np.uint8
    low, top = round(GHOST_ALPHA_MIN * 255), round(GHOST_ALPHA_MAX * 255)
    assert alpha[0, 0] == 0
    assert alpha[0, 16] == low
    assert abs(int(alpha[0, 32]) - round((GHOST_ALPHA_MIN + GHOST_ALPHA_MAX) / 2 * 255)) <= 1
    assert alpha[0, 48] == top and alpha[0, 64] == top and alpha[20, 80] == top
    assert (alpha[32:, :] == 0).all() and (alpha[:, 96:] == 0).all()


# 7. 덩어리 규칙: z ≥ Z_LOW 라도 8방향 연결 덩어리가 GHOST_MIN_REGION(8) 블록 미만이면 안 칠함
#    → 7블록 줄·혼자 튀는 블록은 투명 / 대각선으로만 이어진 8블록은 한 덩어리라 칠함
def test_alpha_small_regions_not_painted():
    score = np.zeros((12, 20), dtype=np.float32)
    score[1, 1:1 + GHOST_MIN_REGION - 1] = GHOST_Z_MAX       # 가로 7블록 → 안 칠함
    score[5, 15] = GHOST_Z_MAX                                # 혼자 1블록 → 안 칠함
    for i in range(GHOST_MIN_REGION):                         # 대각선 8블록 → 칠함
        score[3 + i, 2 + i] = GHOST_Z_HIGH
    alpha = ghost_alpha(score, 12 * GHOST_BLOCK, 20 * GHOST_BLOCK)
    painted = alpha[::GHOST_BLOCK, ::GHOST_BLOCK] > 0         # 블록당 한 픽셀
    assert not painted[1].any()
    assert not painted[5, 15]
    assert all(painted[3 + i, 2 + i] for i in range(GHOST_MIN_REGION))
    assert painted.sum() == GHOST_MIN_REGION


# 8. 실제 흐름(ghost_map → ghost_alpha): 붙인 영역은 대부분 칠해지고, 편집 없는 사진은 거의 안 칠해짐
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_alpha_paints_spliced_region(seed):
    stored, mask = _spliced(seed)
    alpha = ghost_alpha(ghost_map(stored, is_jpeg=True), *stored.shape[:2])
    painted = alpha[::GHOST_BLOCK, ::GHOST_BLOCK] > 0
    assert painted[mask].mean() > 0.8
    assert painted[~mask].mean() < 0.02


# 깨끗한 사진(한 번 저장)은 거의 칠해지지 않음
@pytest.mark.parametrize("seed,quality", [(10, 92), (11, 85), (12, 75), (13, 95)])
def test_alpha_clean_photo_mostly_unpainted(seed, quality):
    stored = _roundtrip(_texture(384, 512, seed), quality)
    alpha = ghost_alpha(ghost_map(stored, is_jpeg=True), *stored.shape[:2])
    assert (alpha > 0).mean() < 0.01  # 칠해진 픽셀 비율 1% 미만 (저장소 밖 측정: 실제 사진 0.27%)


# 9. ghost_alpha: 빈 지도·NaN·Inf 도 예외 없이 처리
@pytest.mark.parametrize("score", [
    np.zeros((0, 0), np.float32),
    np.full((4, 4), np.nan, np.float32),
    np.full((4, 4), np.inf, np.float32),  # Inf → Z_MAX 로 보고 16블록 덩어리라 칠함
])
def test_alpha_odd_scores(score):
    alpha = ghost_alpha(score, 70, 70)
    assert alpha.shape == (70, 70) and alpha.dtype == np.uint8


# 10. blend_overlay: 원본과 같은 크기, 불투명도 0 인 곳은 원본 픽셀 그대로, 칠한 곳은 빨강이 늘어남
def test_blend_keeps_unmarked_pixels():
    rgb = _texture(600, 130, 6)  # 512행 조각 경계를 넘는 크기
    score = np.zeros((600 // GHOST_BLOCK, 130 // GHOST_BLOCK), np.float32)
    score[2:5, 1:4] = GHOST_Z_MAX  # 3×3 = 9블록 덩어리 (8 이상이라 칠함)
    alpha = ghost_alpha(score, *rgb.shape[:2])
    out = blend_overlay(rgb, alpha)
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert np.array_equal(out[alpha == 0], rgb[alpha == 0])
    marked = alpha > 0
    assert out[marked][:, 0].astype(int).mean() > rgb[marked][:, 0].astype(int).mean()


# 11. blend_overlay: 크기가 다르면 예외 (부르는 쪽이 잡아서 이미지 없음 처리)
def test_blend_shape_mismatch_raises():
    with pytest.raises(ValueError):
        blend_overlay(np.zeros((32, 32, 3), np.uint8), np.zeros((16, 32), np.uint8))


# 12. 반복 무늬: 블록 절반 이상이 같은 무늬면 MAD=0 → 그 품질은 빼서 반복 아닌 텍스처가 통째로 칠해지지 않음
#     (검토 때 쓴 합성 사진: 16px 무늬 반복 62.5% + 일반 텍스처 37.5%, q90 → 고치기 전 텍스처 100% 칠해짐)
def test_repeated_pattern_not_painted():
    rng = np.random.default_rng(0)
    tile = np.clip(cv2.GaussianBlur(rng.normal(128, 50, (16, 16, 3)).astype(np.float32), (0, 0), 1), 0, 255).astype(np.uint8)
    img = np.tile(tile, (32, 32, 1))  # 512×512 반복 무늬
    img[:, 320:] = np.clip(
        cv2.GaussianBlur(rng.normal(128, 50, (512, 192, 3)).astype(np.float32), (0, 0), 1.2), 0, 255
    ).astype(np.uint8)  # 오른쪽 37.5% 는 일반 텍스처
    stored = _roundtrip(img, 90)
    alpha = ghost_alpha(ghost_map(stored, is_jpeg=True), *stored.shape[:2])
    assert (alpha[:, 320:] > 0).mean() < 0.05
    assert (alpha > 0).mean() < 0.05


# 13. 24MP 초과 판정: 가로×세로 > 24,000,000 이면 True (딱 24,000,000 은 계산함)
#     → ghost_map 도 None (메모리 없이 만든 큰 배열 뷰로 확인)
def test_too_large_boundary():
    assert not too_large(4000, 6000)                   # 24,000,000 → 계산
    assert too_large(4000, 6001)                       # 24,004,000 → 건너뜀
    assert too_large(6000, 4001)
    big = np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (4000, 6001, 3))  # 실제 메모리는 3바이트
    assert big.shape[0] * big.shape[1] > GHOST_MAX_PIXELS
    assert ghost_map(big, is_jpeg=True) is None


# ── Stage 2 연결 (analyze_forensics 의 ghost_out_path) ─────────────────

# 편집 사진(q70 조각 + q92 저장)의 JPEG 바이트 (방향 태그 선택)
# 1. 픽셀은 "파일에 저장된 방향" 그대로 → orientation=6 이면 화면에서는 시계 방향 90도로 돌아 보임
# 2. 기본 크기 260×390 은 16 배수가 아님 → 오른쪽·아래 가장자리(투명) 처리도 같이 확인
def _spliced_jpeg(orientation: int | None = None, h: int = 260, w: int = 390) -> tuple[bytes, np.ndarray]:
    img = _texture(h, w, 20)
    low = _roundtrip(img, 70)
    edited = img.copy()
    edited[64:160, 32:128] = low[64:160, 32:128]
    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[64:160, 32:128] = True
    exif = Image.Exif()
    if orientation is not None:
        exif[TAG_ORIENTATION] = orientation
    buf = io.BytesIO()
    Image.fromarray(edited).save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    return buf.getvalue(), mask


# 저장된 ghost 이미지 → RGB 배열
def _read_rgb(path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


# 빨강이 얼마나 더해졌는지 (R − G 평균) → 칠한 곳이 칠하지 않은 곳보다 커야 함
def _redness(arr: np.ndarray, mask: np.ndarray) -> float:
    return float(arr[mask][:, 0].astype(int).mean() - arr[mask][:, 1].astype(int).mean())


# ELA·FFT 수치·판정 칸만 모은 튜플 (경로 칸 제외) → ghost 유무와 상관없이 같아야 함
def _numbers(r: s2.ForensicsResult) -> tuple:
    return (r.fft_hf_ratio, r.fft_slope, r.ela_mean, r.ela_std, r.ela_top5_concentration,
            r.fft_delta, r.fft_detail, r.ela_delta, r.ela_detail, r.ela_active_area_ratio)


# stage2 가 받는 DQ 상태를 DQ_SKIP(계산 대상 아님)으로 고정 → ghost 단독 경로(3·8)
# 1. 14·15 는 ghost 저장·방향 따라가기를 보는 테스트라 DQ 판단과 분리함 (이 사진은 실제로는 DQ 흔적 없음 → 안 칠함, 20 참고)
def _ghost_only(monkeypatch) -> None:
    monkeypatch.setattr(s2.ela_dq, "dq_map_status", lambda _raw: (s2.ela_dq.DQ_SKIP, None))


# 14. JPEG → ghost 이미지 저장(원본과 같은 크기) + ELA·FFT 수치는 ghost 없이 부른 것과 완전히 같음
def test_stage2_saves_ghost_and_keeps_numbers(tmp_path, monkeypatch):
    _ghost_only(monkeypatch)
    raw, mask = _spliced_jpeg()
    pre = preprocess_bytes(raw)
    without = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "a_ela.png")
    with_ghost = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "b_ela.png", tmp_path / "b_ghost.jpg")
    assert _numbers(with_ghost) == _numbers(without)
    assert with_ghost.ghost_image_path == tmp_path / "b_ghost.jpg"
    shown = _read_rgb(tmp_path / "b_ghost.jpg")
    assert shown.shape == pre.original_rgb.shape
    assert _redness(shown, mask) > _redness(shown, ~mask) + 20  # 붙인 곳이 칠해짐


# 15. EXIF 방향 1~8 (뒤집힌 방향 2·4·5·7 포함): ghost 이미지가 화면 방향(original_rgb)과 같은 크기,
#     칠한 위치도 화면 방향으로 돌아감 (16 배수가 아닌 크기 → 가장자리 포함)
#     → 기대 위치 = stage2 _TO_DISPLAY[방향](저장 방향 마스크), 방향 1 은 그대로
@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_stage2_ghost_follows_orientation(tmp_path, monkeypatch, orientation):
    _ghost_only(monkeypatch)
    raw, mask = _spliced_jpeg(orientation=orientation)
    pre = preprocess_bytes(raw)
    shown_mask = s2._TO_DISPLAY[orientation](mask) if orientation != 1 else mask
    assert pre.original_rgb.shape[:2] == shown_mask.shape  # Stage 0 이 같은 방향으로 돌림
    r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "ela.png", tmp_path / "ghost.jpg")
    shown = _read_rgb(r.ghost_image_path)
    assert shown.shape == pre.original_rgb.shape
    assert _redness(shown, shown_mask) > _redness(shown, ~shown_mask) + 20


# 16. JPEG 이 아닌 원본(PNG·무손실 WEBP·손실 WEBP) → ghost 계산 안 함, 파일도 없음
@pytest.mark.parametrize("fmt,kwargs,mime", [
    ("PNG", {}, "image/png"),
    ("WEBP", {"lossless": True}, "image/webp"),
    ("WEBP", {"quality": 90}, "image/webp"),
])
def test_stage2_non_jpeg_no_ghost(tmp_path, fmt, kwargs, mime):
    arr = _texture(256, 256, 21)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt, **kwargs)
    r = s2.analyze_forensics(arr, buf.getvalue(), mime, tmp_path / "ela.png", tmp_path / "ghost.jpg")
    assert r.ghost_image_path is None
    assert not (tmp_path / "ghost.jpg").exists()


# 17. ghost 계산·저장이 예외를 내도 analyze_forensics 는 예외 없음 + 수치 그대로 + 이미지 없음
#     → 이 사진은 실제로 DQ 흔적 없음이라 고정 없이는 ghost 점수·섞기 전에 끝남 → DQ_SKIP 으로 고정해 실패 함수까지 가게 함 (이슈 #79)
@pytest.mark.parametrize("target", ["ghost_gray", "ghost_map_from_gray", "blend_overlay"])
def test_stage2_ghost_failure_is_isolated(tmp_path, monkeypatch, target):
    _ghost_only(monkeypatch)
    raw, _ = _spliced_jpeg()
    pre = preprocess_bytes(raw)
    normal = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "a_ela.png")

    hits = []

    def boom(*args, **kwargs):
        hits.append(target)
        raise RuntimeError("일부러 낸 오류")

    monkeypatch.setattr(s2.ela_ghost, target, boom)
    r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "b_ela.png", tmp_path / "ghost.jpg")
    assert hits == [target]                     # 실패 함수까지 실제로 감 (칠할 곳 없음으로 일찍 끝나 헛통과하지 않게)
    assert _numbers(r) == _numbers(normal)
    assert r.ghost_image_path is None
    assert not (tmp_path / "ghost.jpg").exists()


# 18. 이상한 입력(작은 사진·잘못된 배열)도 예외 없이 None + ghost 파일도 안 생김
@pytest.mark.parametrize("arr", [np.zeros((40, 40, 3), np.uint8), np.zeros((128, 128), np.uint8), np.zeros((0, 0, 3), np.uint8)])
def test_stage2_odd_inputs_no_ghost(tmp_path, arr):
    r = s2.analyze_forensics(arr, b"\xff\xd8\xff", "image/jpeg", tmp_path / "ela.png", tmp_path / "ghost.jpg")
    assert r.ghost_image_path is None
    assert not (tmp_path / "ghost.jpg").exists()


# 19. 24MP 초과 JPEG → ghost 만 건너뜀: 계산 함수를 부르지 않고 info 로그 + None + 파일 없음
#     → ELA·FFT 는 analyze_forensics 에서 따로 계산되므로 여기서는 _safe_ghost 만 직접 확인 (큰 배열은 메모리 없는 뷰)
def test_stage2_large_photo_skips_ghost(tmp_path, monkeypatch, caplog):
    big = np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (6001, 4000, 3))

    def must_not_run(*args, **kwargs):
        raise AssertionError("24MP 초과인데 ghost 를 계산함")

    for name in ("ghost_map", "ghost_gray", "ghost_map_from_gray"):
        monkeypatch.setattr(s2.ela_ghost, name, must_not_run)
    monkeypatch.setattr(s2.ela_dq, "dq_map_status", must_not_run)
    with caplog.at_level(logging.INFO, logger=s2.logger.name):
        out = s2._safe_ghost(big, b"\xff\xd8\xff", "image/jpeg", tmp_path / "ghost.jpg")
    assert out is None
    assert not (tmp_path / "ghost.jpg").exists()
    assert any(rec.levelno == logging.INFO and "건너뜀" in rec.getMessage() for rec in caplog.records)
    assert not any(rec.levelno >= logging.WARNING for rec in caplog.records)  # 실패가 아니라 경고 로그 없음


# 20. 같은 편집 사진(압축 안 한 바탕 + 예전 q70 JPEG 조각 + q92 한 번 저장)을 고정 없이 돌리면 DQ 흔적 없음 → 안 칠함 (이슈 #73)
#     → 이런 편집은 이 지도로 찾지 않음: 실제 사진으로 같은 방식의 합성(g 벤치)을 만들면 ghost 단독(3·8) 정밀도 4.9% 였음
#     → 그림을 만들지 않고, ghost 점수·불투명도도 계산하지 않음 (이슈 #79)
def test_stage2_single_save_splice_not_painted(tmp_path, monkeypatch):
    raw, _ = _spliced_jpeg()
    assert s2.ela_dq.dq_map_status(raw)[0] == s2.ela_dq.DQ_NO_TRACE
    pre = preprocess_bytes(raw)

    def must_not_run(*args, **kwargs):
        raise AssertionError("DQ 흔적 없음인데 ghost 점수·불투명도를 계산함")

    monkeypatch.setattr(s2.ela_ghost, "ghost_map_from_gray", must_not_run)
    monkeypatch.setattr(s2, "_ghost_alpha_with_dq", must_not_run)
    r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "ela.png", tmp_path / "ghost.jpg")
    assert r.ghost_image_path is None
    assert not (tmp_path / "ghost.jpg").exists()


# 21. ghost_map 을 두 조각(ghost_gray → ghost_map_from_gray)으로 나눠 불러도 결과가 비트까지 같음 (이슈 #79)
#     → stage2 는 두 조각을 따로 부름 (사이에 DQ 상태 확인), 테스트·저장소 밖 측정은 ghost_map 그대로
@pytest.mark.parametrize("seed", [0, 1])
def test_ghost_map_split_matches(seed):
    stored = _roundtrip(_spliced(seed)[0], 92)
    gray = s2.ela_ghost.ghost_gray(stored, True)
    assert gray is not None and gray.dtype == np.uint8 and gray.ndim == 2
    np.testing.assert_array_equal(s2.ela_ghost.ghost_map_from_gray(gray), ghost_map(stored, True))


# 22. ghost_gray 가 None 인 경우 = ghost_map 이 None 인 경우 (JPEG 아님·형태 이상·작음·단색)
@pytest.mark.parametrize("arr,is_jpeg", [
    (_texture(128, 128, 3), False),
    (np.zeros((128, 128), np.uint8), True),
    (_texture(40, 300, 4), True),
    (np.full((128, 128, 3), 77, np.uint8), True),
])
def test_ghost_gray_none_matches_ghost_map(arr, is_jpeg):
    assert s2.ela_ghost.ghost_gray(arr, is_jpeg) is None
    assert ghost_map(arr, is_jpeg) is None


# DQ 상태 spy: dq_map_status 를 부른 횟수를 셈 (진짜 계산은 그대로)
def _count_dq(monkeypatch) -> list:
    calls = []
    real = s2.ela_dq.dq_map_status

    def spy(raw):
        out = real(raw)
        calls.append(out[0])
        return out

    monkeypatch.setattr(s2.ela_dq, "dq_map_status", spy)
    return calls


# JPEG 바이트 (메모리에서만)
def _jpeg_bytes(arr: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# 23. ghost 점수가 None 인 JPEG(단색·짧은 변 < 64) → DQ 를 부르지 않음 + 그림 없음 (순서를 바꿔도 계산이 늘지 않음, 이슈 #79)
@pytest.mark.parametrize("arr", [np.full((256, 256, 3), 90, np.uint8), _texture(40, 300, 5)])
def test_stage2_no_ghost_score_never_calls_dq(tmp_path, monkeypatch, arr):
    def must_not_run(_raw):
        raise AssertionError("ghost 점수가 없는 사진인데 DQ 를 계산함")

    monkeypatch.setattr(s2.ela_dq, "dq_map_status", must_not_run)
    pre = preprocess_bytes(_jpeg_bytes(arr, 92))
    r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "ela.png", tmp_path / "ghost.jpg")
    assert r.ghost_image_path is None
    assert not (tmp_path / "ghost.jpg").exists()


# 24. DQ 흔적 없음 → ghost_gray 1번·DQ 1번, ghost 점수는 안 부름 → 그림 없음 + info 로그 한 줄 + 경고 없음 + 수치 그대로
def test_stage2_no_trace_skips_ghost_score(tmp_path, monkeypatch, caplog):
    raw, _ = _spliced_jpeg()
    pre = preprocess_bytes(raw)
    normal = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "a_ela.png")
    dq_calls = _count_dq(monkeypatch)
    seen = {"gray": 0, "score": 0}
    real_gray, real_score = s2.ela_ghost.ghost_gray, s2.ela_ghost.ghost_map_from_gray

    def spy_gray(*args, **kwargs):
        seen["gray"] += 1
        return real_gray(*args, **kwargs)

    def spy_score(*args, **kwargs):
        seen["score"] += 1
        return real_score(*args, **kwargs)

    monkeypatch.setattr(s2.ela_ghost, "ghost_gray", spy_gray)
    monkeypatch.setattr(s2.ela_ghost, "ghost_map_from_gray", spy_score)
    with caplog.at_level(logging.INFO, logger=s2.logger.name):
        r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "b_ela.png", tmp_path / "ghost.jpg")
    assert dq_calls == [s2.ela_dq.DQ_NO_TRACE]
    assert seen == {"gray": 1, "score": 0}
    assert r.ghost_image_path is None and not (tmp_path / "ghost.jpg").exists()
    assert _numbers(r) == _numbers(normal)
    infos = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO and "칠할 곳 없음" in rec.getMessage()]
    assert len(infos) == 1 and "DQ 흔적 없음" in infos[0]
    assert not [rec for rec in caplog.records if rec.levelno >= logging.WARNING]


# 25. 흔적 없음이 아닌데 기준을 넘는 칸이 없음(ghost 단독·결합 경로) → 그림 없음 + info 로그 한 줄 + 경고 없음 + 수치 그대로
#     → 불투명도 함수를 0 배열로 바꿔 "칠할 곳 없음" 을 만듦 (칠하는 규칙과 무관하게 저장 여부만 확인)
@pytest.mark.parametrize("path", ["ghost_only", "combined"])
def test_stage2_nothing_to_paint_saves_nothing(tmp_path, monkeypatch, caplog, path):
    raw, _ = _spliced_jpeg()
    pre = preprocess_bytes(raw)
    normal = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "a_ela.png")
    if path == "ghost_only":
        _ghost_only(monkeypatch)
        monkeypatch.setattr(s2.ela_ghost, "ghost_alpha", lambda score, h, w, **kw: np.zeros((h, w), np.uint8))
    else:
        g = ghost_map(pre.original_rgb, True)  # 방향 태그 없음 → 저장 방향 = 화면 방향
        fake = (np.zeros(g.shape, np.float32), np.zeros(g.shape, bool))
        monkeypatch.setattr(s2.ela_dq, "dq_map_status", lambda _raw: (s2.ela_dq.DQ_OK, fake))
        monkeypatch.setattr(s2.ela_ghost, "combined_alpha", lambda gz, dq, hold, h, w: np.zeros((h, w), np.uint8))
    with caplog.at_level(logging.INFO, logger=s2.logger.name):
        r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "b_ela.png", tmp_path / "ghost.jpg")
    assert r.ghost_image_path is None and not (tmp_path / "ghost.jpg").exists()
    assert _numbers(r) == _numbers(normal)
    infos = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO and "칠할 곳 없음" in rec.getMessage()]
    assert len(infos) == 1 and "기준 넘는 칸 없음" in infos[0]
    assert not [rec for rec in caplog.records if rec.levelno >= logging.WARNING]
