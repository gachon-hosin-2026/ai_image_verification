# DCT 이중 압축 흔적(DQ) 지도 테스트
# 1. numpy·Pillow 로 메모리에서 합성 사진을 만들어(무작위는 시드 고정) ela_dq.dq_z 를 직접 부름
#    → "q75 로 저장된 사진에 압축 안 한 다른 사진 조각을 붙이고 q92 로 저장" 하면 붙인 블록 z 가 높아야 함
# 2. 실행: backend 폴더에서 python -m pytest tests/test_ela_dq.py -q
# 3. 뒤쪽 "Stage 2 결합" 절은 stage2_forensics._safe_ghost 의 결합 분기(DQ 있음·계산 대상 아님(DQ_SKIP)·실패·크기 다름, 방향 6)를 확인
# 4. "보류 칸 결합" 절은 ela_ghost.combined_alpha 의 칸별 기준(보류 칸 ghost ≥ 3 / 나머지 결합 ≥ 4)을 확인
# 5. 마지막 "DQ 흔적 없음" 절은 dq_map_status 상태 나누기와 흔적 없음이면 칠하지 않는 stage2 분기를 확인 (이슈 #73)
import io
import logging

import cv2
import numpy as np
import pytest
from PIL import Image

from app.pipeline import ela_dq
from app.pipeline import stage2_forensics as s2
from app.pipeline.ela_dq import DQ_Z_MAX, dq_z
from app.pipeline.ela_ghost import (
    GHOST_ALPHA_MAX,
    GHOST_ALPHA_MIN,
    GHOST_BLOCK,
    GHOST_DQ_MIN_REGION,
    GHOST_DQ_Z_LOW,
    GHOST_MIN_REGION,
    GHOST_Z_HIGH,
    GHOST_Z_LOW,
    GHOST_Z_MAX,
    _paint_mask,
    combine_dq,
    combined_alpha,
    ghost_alpha,
    ghost_map,
)
from app.pipeline.stage0_preprocess import preprocess_bytes

# EXIF 방향 태그 번호 (test_ela_ghost 와 같음)
TAG_ORIENTATION = 0x0112


# 결합 기준(z ≥ GHOST_DQ_Z_LOW · 8방향 GHOST_DQ_MIN_REGION 블록 덩어리)으로 칠할 덩어리가 있는지
def _has_region(z: np.ndarray) -> bool:
    return bool(_paint_mask(z, GHOST_DQ_Z_LOW, GHOST_DQ_MIN_REGION).any())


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


# 편집 사진 배열 만들기: q75 로 저장했다 읽은 바탕 + 압축 안 한 다른 텍스처 조각 (저장은 부르는 쪽, 보통 q92)
# 1. 바탕은 q75 → q92 두 번 양자화, 조각은 q92 한 번 → 조각만 주기 무늬가 없음
# 2. rows·cols = 조각 위치 (바탕과 조각 텍스처의 같은 자리를 바꿔 넣음)
def _host_with_patch(h: int, w: int, seed: int, donor_seed: int, rows: slice, cols: slice) -> np.ndarray:
    host = _decode(_jpeg(_texture(h, w, seed), 75))
    host[rows, cols] = _texture(h, w, donor_seed)[rows, cols]
    return host


# 편집 사진 JPEG 바이트: _host_with_patch(정사각형, 조각 16 배수 정렬) → 전체 q92 저장
# 1. 돌려주는 mask = 붙인 16×16 블록 위치
def _spliced(seed: int, size: int = 384, top: int = 128, side: int = 128) -> tuple[bytes, np.ndarray]:
    box = slice(top, top + side)
    host = _host_with_patch(size, size, seed, seed + 100, box, box)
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
    assert z[mask].mean() >= GHOST_DQ_Z_LOW
    assert _has_region(z)
    assert z[mask].mean() > z[~mask].mean() + 5


# 2. q92 로 한 번만 저장 → 흔적 없음(None) 이거나, 결합 기준(z ≥ 4·GHOST_DQ_MIN_REGION(12)블록 덩어리)으로 칠할 덩어리 없음
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_single_save_nothing_to_paint(seed):
    z = dq_z(_jpeg(_texture(384, 384, seed), 92))
    if z is not None:
        assert not _has_region(z)


# 3. 출력 크기 = (h//16, w//16) (16 배수 아닌 크기·세로 사진 포함), float32·유한값·0~DQ_Z_MAX
@pytest.mark.parametrize("h,w", [(384, 384), (260, 390), (391, 263)])
def test_output_shape_and_range(h, w):
    host = _host_with_patch(h, w, 5, 6, slice(64, 160), slice(32, 128))
    z = dq_z(_jpeg(host, 92))
    assert z is not None
    assert z.shape == (h // GHOST_BLOCK, w // GHOST_BLOCK)
    assert z.dtype == np.float32
    assert np.isfinite(z).all()
    assert z.min() >= 0.0 and z.max() <= DQ_Z_MAX


# 3-1. 흑백(L) JPEG (양자화 표가 밝기 1개뿐) 도 밝기 그대로 씀
def test_grayscale_jpeg_supported():
    box = slice(128, 256)
    gray = cv2.cvtColor(_host_with_patch(384, 384, 7, 8, box, box), cv2.COLOR_RGB2GRAY)
    raw = _jpeg(gray, 92)
    with Image.open(io.BytesIO(raw)) as im:
        assert im.mode == "L" and len(im.quantization) == 1
    z = dq_z(raw)
    assert z is not None
    mask = np.zeros(z.shape, dtype=bool)
    mask[8:16, 8:16] = True                               # 붙인 조각 블록 (128~256 픽셀)
    assert z[mask].mean() >= GHOST_DQ_Z_LOW               # 테스트 1 과 같은 기준
    assert z[mask].mean() > z[~mask].mean() + 5


# PNG·CMYK JPEG 바이트
def _png() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_texture(256, 256, 9)).save(buf, format="PNG")
    return buf.getvalue()


# CMYK JPEG (DQ 계산을 건너뛰어야 하는 입력)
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
        assert ela_dq.dq_map(raw) is None
        assert ela_dq.dq_map_status(raw) == (ela_dq.DQ_FAILED, None)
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


# ── 결합 함수 (ela_ghost.combine_dq · ghost_alpha 인자) ─────────────────

# 예전(#31) ghost_alpha 를 그대로 옮긴 기준 구현 → 기본값 호출 결과가 이것과 픽셀까지 같아야 함
def _old_ghost_alpha(score: np.ndarray, h: int, w: int) -> np.ndarray:
    z = np.nan_to_num(score.astype(np.float32), nan=0.0, posinf=GHOST_Z_MAX, neginf=0.0)
    span = GHOST_Z_HIGH - GHOST_Z_LOW
    level = GHOST_ALPHA_MIN + (GHOST_ALPHA_MAX - GHOST_ALPHA_MIN) * np.clip((z - GHOST_Z_LOW) / span, 0.0, 1.0)
    hot = (z >= GHOST_Z_LOW).astype(np.uint8)
    paint = hot.astype(bool)
    if hot.size and hot.any():
        _, labels, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= GHOST_MIN_REGION
        keep[0] = False
        paint = keep[labels]
    blocks = np.where(paint, np.rint(level * 255.0), 0).astype(np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    if blocks.size:
        big = np.repeat(np.repeat(blocks, GHOST_BLOCK, axis=0), GHOST_BLOCK, axis=1)
        ch, cw = min(h, big.shape[0]), min(w, big.shape[1])
        alpha[:ch, :cw] = big[:ch, :cw]
    return alpha


# 9. ghost_alpha 기본값 = 예전 결과와 픽셀까지 같음 (무작위 점수 지도 여러 개, NaN·Inf 포함)
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_ghost_alpha_default_unchanged(seed):
    rng = np.random.default_rng(seed)
    score = rng.gamma(1.5, 1.6, (20, 27)).astype(np.float32)
    score[3, 4], score[5, 6], score[7, 8] = np.nan, np.inf, -np.inf
    h, w = 20 * GHOST_BLOCK + 7, 27 * GHOST_BLOCK + 3
    np.testing.assert_array_equal(ghost_alpha(score, h, w), _old_ghost_alpha(score, h, w))


# 10. z_low·min_region 인자: 같은 점수라도 기준을 올리면 덜 칠하고, 덩어리 기준을 올리면 작은 덩어리는 안 칠함
def test_ghost_alpha_threshold_args():
    score = np.zeros((12, 12), np.float32)
    score[1:4, 1:4] = 3.5          # 9블록, z 3.5 → 기본(3·8) 칠함 / 결합 기준(4) 안 칠함
    score[6:9, 6:10] = 5.0         # 12블록, z 5 → 결합 기준(4·12) 칠함 / 덩어리 16 안 칠함
    h = w = 12 * GHOST_BLOCK
    a_default = ghost_alpha(score, h, w)
    a_dq = ghost_alpha(score, h, w, z_low=GHOST_DQ_Z_LOW, min_region=GHOST_DQ_MIN_REGION)
    a_big = ghost_alpha(score, h, w, z_low=GHOST_DQ_Z_LOW, min_region=16)
    px = lambda r, c: (r * GHOST_BLOCK + 1, c * GHOST_BLOCK + 1)  # noqa: E731
    assert a_default[px(2, 2)] > 0 and a_dq[px(2, 2)] == 0
    assert a_dq[px(7, 7)] > 0 and a_big[px(7, 7)] == 0
    # 결합 기준의 불투명도 시작점도 z_low 기준: z = 4 → GHOST_ALPHA_MIN
    edge = np.full((4, 4), GHOST_DQ_Z_LOW, np.float32)
    a_edge = ghost_alpha(edge, 4 * GHOST_BLOCK, 4 * GHOST_BLOCK, z_low=GHOST_DQ_Z_LOW, min_region=GHOST_DQ_MIN_REGION)
    assert a_edge[0, 0] == round(GHOST_ALPHA_MIN * 255)


# 11. combine_dq = 두 z 평균 (NaN·Inf 정리, 0~GHOST_Z_MAX), 크기가 다르면 ValueError
def test_combine_dq_mean_and_shape():
    g = np.array([[0, 4, 10], [np.nan, np.inf, 2]], np.float32)
    d = np.array([[8, 4, 10], [6, 0, -np.inf]], np.float32)
    out = combine_dq(g, d)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[4, 4, 10], [3, 5, 1]])
    with pytest.raises(ValueError):
        combine_dq(np.zeros((2, 3), np.float32), np.zeros((3, 2), np.float32))


# ── Stage 2 결합 (_safe_ghost → _ghost_alpha_with_dq) ─────────────────

# 결합 테스트용 JPEG: q75 로 저장된 바탕 + 압축 안 한 다른 텍스처 조각 → q92 저장 (방향 태그 선택)
# 1. 픽셀은 "파일에 저장된 방향" 그대로 → orientation=6 이면 화면에서는 시계 방향 90도로 돌아 보임
# 2. 크기 384×512 (세로×가로), 조각은 저장 방향 [96:224, 64:192] (16 배수 정렬) → mask 는 픽셀 단위
def _web_spliced_jpeg(orientation: int | None = None) -> tuple[bytes, np.ndarray]:
    h, w = 384, 512
    host = _host_with_patch(h, w, 30, 31, slice(96, 224), slice(64, 192))
    mask = np.zeros((h, w), dtype=bool)
    mask[96:224, 64:192] = True
    exif = Image.Exif()
    if orientation is not None:
        exif[TAG_ORIENTATION] = orientation
    return _jpeg(host, 92, exif=exif.tobytes()), mask


# 저장된 ghost 이미지 → RGB 배열
def _read_rgb(path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


# 빨강이 얼마나 더해졌는지 (R − G 평균)
def _redness(arr: np.ndarray, mask: np.ndarray) -> float:
    return float(arr[mask][:, 0].astype(int).mean() - arr[mask][:, 1].astype(int).mean())


# ELA·FFT 수치·판정 칸만 모은 튜플 → DQ 결합과 상관없이 같아야 함
def _numbers(r: s2.ForensicsResult) -> tuple:
    return (r.fft_hf_ratio, r.fft_slope, r.ela_mean, r.ela_std, r.ela_top5_concentration,
            r.fft_delta, r.fft_detail, r.ela_delta, r.ela_detail, r.ela_active_area_ratio)


# ghost_alpha·combined_alpha 를 감싸 어느 쪽이 불렸는지 기록 → 결합 분기를 탔는지 확인
# 1. ghost 만: (z_low, min_region) / 결합: COMBINED
COMBINED = "combined"


# Stage 2 가 어떤 투명도 함수를 어떤 값으로 불렀는지 기록
def _spy_alpha(monkeypatch) -> list:
    calls = []
    real_ghost, real_combined = s2.ela_ghost.ghost_alpha, s2.ela_ghost.combined_alpha

    def spy_ghost(score, h, w, z_low=GHOST_Z_LOW, min_region=GHOST_MIN_REGION):
        calls.append((z_low, min_region))
        return real_ghost(score, h, w, z_low=z_low, min_region=min_region)

    def spy_combined(ghost_z, dq, hold, h, w):
        calls.append(COMBINED)
        return real_combined(ghost_z, dq, hold, h, w)

    monkeypatch.setattr(s2.ela_ghost, "ghost_alpha", spy_ghost)
    monkeypatch.setattr(s2.ela_ghost, "combined_alpha", spy_combined)
    return calls


# dq_map_status 를 부른 횟수·상태를 기록 (진짜 계산은 그대로)
def _count_dq(monkeypatch) -> list:
    calls = []
    real = s2.ela_dq.dq_map_status

    def spy(raw):
        out = real(raw)
        calls.append(out[0])
        return out

    monkeypatch.setattr(s2.ela_dq, "dq_map_status", spy)
    return calls


# 12. DQ 있음(실제 계산): 결합 기준(combined_alpha)으로 칠함 + 조각이 칠해짐 + ELA·FFT 수치는 ghost 없이 부른 것과 같음
def test_stage2_combined_paints_splice(tmp_path, monkeypatch):
    raw, mask = _web_spliced_jpeg()
    assert dq_z(raw) is not None
    calls = _spy_alpha(monkeypatch)
    pre = preprocess_bytes(raw)
    without = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "a_ela.png")
    dq_calls = _count_dq(monkeypatch)
    r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "b_ela.png", tmp_path / "b_ghost.jpg")
    assert calls == [COMBINED]
    assert dq_calls == [ela_dq.DQ_OK]                                # DQ 는 사진마다 한 번만 (이슈 #79)
    assert _numbers(r) == _numbers(without)
    shown = _read_rgb(r.ghost_image_path)
    assert shown.shape == pre.original_rgb.shape
    assert _redness(shown, mask) > _redness(shown, ~mask) + 20


# 13. DQ 가 정해 준 위치를 칠함 (가짜 DQ 지도: ghost 가 거의 0 인 곳에 z=10 → 평균 5 ≥ 4)
#     → 결합 점수가 실제로 그림에 쓰이는지 위치로 확인
def test_stage2_uses_dq_map(tmp_path, monkeypatch):
    raw, _ = _web_spliced_jpeg()
    pre = preprocess_bytes(raw)
    stored = pre.original_rgb
    base = ghost_map(stored, True)
    fake = np.zeros_like(base)
    fake[16:22, 22:30] = DQ_Z_MAX                                    # 48블록, 조각과 떨어진 곳
    assert not _paint_mask(base)[16:22, 22:30].any()                # ghost 만으로는 이 자리를 안 칠함
    monkeypatch.setattr(s2.ela_dq, "dq_map_status", lambda b: (ela_dq.DQ_OK, (fake, np.zeros(fake.shape, bool))))
    r = s2.analyze_forensics(stored, pre.raw_bytes, pre.mime, tmp_path / "ela.png", tmp_path / "ghost.jpg")
    region = np.zeros(stored.shape[:2], bool)
    region[16 * GHOST_BLOCK:22 * GHOST_BLOCK, 22 * GHOST_BLOCK:30 * GHOST_BLOCK] = True
    shown = _read_rgb(r.ghost_image_path)
    assert _redness(shown, region) > _redness(shown, ~region) + 20


# 14. DQ 계산 대상 아님(DQ_SKIP)·표본 부족(DQ_SPARSE)·DQ 쪽 실패(DQ_FAILED)·부르다 예외·크기 다름
#     → 지금 규칙(z ≥ 3·8블록)으로 ghost 만, 이미지는 그대로 만들어짐. 예외는 경고 로그, 크기 다름은 info 로그. ELA·FFT 수치는 그대로
@pytest.mark.parametrize("case", ["skip", "sparse", "failed", "error", "shape"])
def test_stage2_falls_back_to_ghost_only(tmp_path, monkeypatch, caplog, case):
    raw, mask = _web_spliced_jpeg()
    pre = preprocess_bytes(raw)
    normal = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "a_ela.png")
    dq_calls = []

    def fake(_raw):
        dq_calls.append(case)
        if case == "error":
            raise RuntimeError("일부러 낸 오류")
        if case == "skip":
            return ela_dq.DQ_SKIP, None
        if case == "sparse":
            return ela_dq.DQ_SPARSE, None
        if case == "failed":
            return ela_dq.DQ_FAILED, None
        return ela_dq.DQ_OK, (np.zeros((3, 3), np.float32), np.zeros((3, 3), bool))

    monkeypatch.setattr(s2.ela_dq, "dq_map_status", fake)
    calls = _spy_alpha(monkeypatch)
    with caplog.at_level(logging.INFO, logger=s2.logger.name):
        r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "b_ela.png", tmp_path / "ghost.jpg")
    assert calls == [(GHOST_Z_LOW, GHOST_MIN_REGION)]
    assert dq_calls == [case]                                        # DQ 는 사진마다 한 번만 (이슈 #79)
    assert r.ghost_image_path == tmp_path / "ghost.jpg"
    assert (tmp_path / "ghost.jpg").exists()
    assert _numbers(r) == _numbers(normal)
    warnings = [rec for rec in caplog.records if rec.levelno >= logging.WARNING]
    if case == "error":
        assert any("DQ 지도 계산 실패" in rec.getMessage() for rec in warnings)
    else:
        assert not warnings
    if case == "shape":
        assert any(rec.levelno == logging.INFO and "ghost 만 사용" in rec.getMessage() for rec in caplog.records)


# 15. JPEG 이 아니면 DQ 를 부르지 않음 (PNG 는 ghost 도 None 이라 그림 자체가 없음)
def test_stage2_png_never_calls_dq(tmp_path, monkeypatch):
    def must_not_run(_raw):
        raise AssertionError("PNG 인데 DQ 를 계산함")

    monkeypatch.setattr(s2.ela_dq, "dq_map_status", must_not_run)
    arr = _texture(256, 256, 32)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    r = s2.analyze_forensics(arr, buf.getvalue(), "image/png", tmp_path / "ela.png", tmp_path / "ghost.jpg")
    assert r.ghost_image_path is None


# 16. 세로 사진(EXIF 방향 6): 결합 분기로 칠하고, 칠한 위치가 화면 방향(시계 90도)으로 돌아간 조각 위치와 맞음
#     → 다른 방향(1~8 전체)도 같은 회전 표를 쓰므로 대표로 6 과 뒤집기 포함인 5 를 확인
@pytest.mark.parametrize("orientation", [6, 5])
def test_stage2_combined_follows_orientation(tmp_path, monkeypatch, orientation):
    raw, mask = _web_spliced_jpeg(orientation=orientation)
    calls = _spy_alpha(monkeypatch)
    pre = preprocess_bytes(raw)
    shown_mask = s2._TO_DISPLAY[orientation](mask)
    assert pre.original_rgb.shape[:2] == shown_mask.shape == (512, 384)
    r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "ela.png", tmp_path / "ghost.jpg")
    assert calls == [COMBINED]
    shown = _read_rgb(r.ghost_image_path)
    assert shown.shape == pre.original_rgb.shape
    assert _redness(shown, shown_mask) > _redness(shown, ~shown_mask) + 20


# ── 근거 부족 칸 판단 보류 (DQ_MIN_NONZERO) ─────────────────

# 17. 문턱 바로 아래(3)는 보류, 같거나 위(4·5)는 보류 안 함
def test_hold_mask_threshold():
    c = ela_dq.DQ_MIN_NONZERO
    hold = ela_dq._hold_mask(np.array([[c - 1, c, c + 1, 0]], np.float64))
    assert hold.tolist() == [[True, False, False, True]]


# 18. 보류 칸은 z = 0 이고 중앙값·MAD 에서도 빠짐
#     → 점수가 0 인 칸(계수 없음)이 대부분인 지도에서, 보류하지 않으면 질감 칸이 전부 튀지만 보류하면 안 튐
def test_robust_z_excludes_held_cells():
    rng = np.random.default_rng(0)
    s16 = rng.normal(0.0, 1.0, (20, 20))                  # 계수가 거의 없는 칸: S 가 0 근처에 작게 흩어짐
    s16[:6] = rng.normal(-20.0, 5.0, (6, 20))            # 질감 칸 120 개 (S 음수, 고르게 흩어짐)
    texture = np.zeros((20, 20), bool)
    texture[:6] = True
    nonzero = np.where(texture, 30, 1).astype(np.float64)  # 나머지 280 칸은 0 아닌 계수 1 개
    plain = ela_dq._robust_z(s16)
    held = ela_dq._robust_z(s16, ela_dq._hold_mask(nonzero))
    assert plain[:6].mean() > 3                           # 보류 없음: 계수 없는 칸이 중앙값을 차지 → 질감 칸이 튐
    assert held[:6].mean() < 1                            # 보류: 질감 칸끼리 비교 → 거의 안 튐
    assert (held[6:] == 0).all()
    # 문턱 바로 위 칸(개수 = DQ_MIN_NONZERO)은 계산에 들어감 → 바로 아래(−1)와 결과가 다름
    at = np.where(texture, 30, ela_dq.DQ_MIN_NONZERO).astype(np.float64)
    below = np.where(texture, 30, ela_dq.DQ_MIN_NONZERO - 1).astype(np.float64)
    assert not np.array_equal(ela_dq._robust_z(s16, ela_dq._hold_mask(at)), ela_dq._robust_z(s16, ela_dq._hold_mask(below)))
    np.testing.assert_array_equal(ela_dq._robust_z(s16, ela_dq._hold_mask(at)), plain)


# 19. 전부 보류면 z 는 전부 0 (예외 없음), hold 를 안 주면 예전 계산 그대로
def test_robust_z_all_held_and_default():
    s16 = np.arange(16, dtype=np.float64).reshape(4, 4)
    assert (ela_dq._robust_z(s16, np.ones((4, 4), bool)) == 0).all()
    np.testing.assert_array_equal(ela_dq._robust_z(s16, None), ela_dq._robust_z(s16))


# 20. 실제 사진: 배경이 단색(계수 없음)인 넓은 영역 + q75→q92 질감 + 새 조각 → 단색 칸은 z = 0, 조각은 여전히 높음
def test_flat_background_not_scored():
    host = _host_with_patch(384, 384, 40, 41, slice(64, 192), slice(32, 160))
    host[:, 192:] = 128                                   # 오른쪽 절반 단색 → 계수 0 개 (판단 보류), 조각과 안 겹침
    z = dq_z(_jpeg(host, 92))
    assert z is not None
    assert (z[:, 12:] == 0).all()
    assert z[4:12, 2:10].mean() > z[:, :12][~np.pad(np.ones((8, 8), bool), ((4, 12), (2, 2)))].mean() + 3


# ── 경계 입력 (JPEG 저장 방식·크기) ─────────────────

# 21. 프로그레시브 JPEG: 계수·양자화 표가 기본(baseline)과 같으므로 DQ 지도도 같음
def test_progressive_matches_baseline():
    host = _host_with_patch(384, 384, 50, 51, slice(128, 256), slice(128, 256))
    base = dq_z(_jpeg(host, 92))
    prog_raw = _jpeg(host, 92, progressive=True)
    with Image.open(io.BytesIO(prog_raw)) as im:
        assert im.info.get("progressive") or im.info.get("progression")
    prog = dq_z(prog_raw)
    assert base is not None and prog is not None
    np.testing.assert_array_equal(prog, base)


# 22. 색 샘플링 4:4:4·4:2:0: 밝기(Y) 채널은 같으므로 DQ 지도도 같음 (Pillow subsampling 0 = 4:4:4, 2 = 4:2:0)
def test_chroma_subsampling_does_not_change_map():
    host = _host_with_patch(384, 384, 52, 53, slice(128, 256), slice(128, 256))
    z444 = dq_z(_jpeg(host, 92, subsampling=0))
    z420 = dq_z(_jpeg(host, 92, subsampling=2))
    assert z444 is not None and z420 is not None
    np.testing.assert_array_equal(z444, z420)


# 23-1. 8×8 블록이 DQ_MIN_COEFS(200) 개 미만인 작은 사진 → 어떤 주파수도 표본 200 개를 못 채워 항상 None
#       (짧은 변은 64 이상이라 크기 검사로 걸러지는 것이 아님, 8·16 배수가 아닌 크기 포함)
@pytest.mark.parametrize("h,w", [(64, 64), (67, 131), (100, 73), (96, 96)])
def test_small_sizes_have_no_map(h, w):
    assert (h // 8) * (w // 8) < ela_dq.DQ_MIN_COEFS
    host = _host_with_patch(h, w, 54, 55, slice(16, 48), slice(16, 48))
    assert dq_z(_jpeg(host, 92)) is None


# 23-2. 가로·세로가 8·16 배수가 아닌 크기(세로·가로 사진 모두)에서 지도가 나옴
#       → (h//16, w//16) 크기의 유한한 0~DQ_Z_MAX, 끝의 8 배수 밖 픽셀·홀수 블록 줄은 버려짐 (ghost 점수와 같은 격자)
#       → 붙인 조각([16:48, 16:48] = 16칸 블록 1~2 줄·열)이 나머지보다 뚜렷이 높음
@pytest.mark.parametrize("h,w", [(129, 257), (136, 200), (200, 136), (263, 391)])
def test_odd_sizes_have_map(h, w):
    host = _host_with_patch(h, w, 54, 55, slice(16, 48), slice(16, 48))
    z = dq_z(_jpeg(host, 92))
    assert z is not None
    assert z.shape == (h // GHOST_BLOCK, w // GHOST_BLOCK)
    assert z.dtype == np.float32
    assert np.isfinite(z).all() and z.min() >= 0.0 and z.max() <= DQ_Z_MAX
    mask = np.zeros(z.shape, dtype=bool)
    mask[1:3, 1:3] = True
    assert z[mask].mean() > z[~mask].mean() + 5


# ── 디코드 (RGB 그대로 저장한 JPEG · 밝기 표 번호 · 밝기만 디코드) ─────────────────

# RGB 를 YCbCr 로 바꾸지 않고 그대로 저장한 JPEG (Pillow keep_rgb → Adobe transform 0 + 성분 번호 R·G·B)
def _rgb_stored_jpeg() -> bytes:
    host = _host_with_patch(384, 384, 60, 61, slice(128, 256), slice(128, 256))
    return _jpeg(host, 92, keep_rgb=True)


# 24. RGB 그대로 저장한 JPEG → dq_z 는 경고 없이 None
def test_rgb_stored_jpeg_quietly_none(caplog):
    raw = _rgb_stored_jpeg()
    with Image.open(io.BytesIO(raw)) as im:
        assert im.info.get("adobe_transform") == 0
        assert ela_dq._stored_as_rgb(im)
    with caplog.at_level(logging.WARNING):
        assert dq_z(raw) is None
    assert not caplog.records


# 25. RGB 그대로 저장한 JPEG 의 Stage 0 → Stage 2 전체 경로: 경고·traceback 없이 ghost 만으로 그림이 만들어짐
def test_rgb_stored_jpeg_full_path(tmp_path, monkeypatch, caplog):
    raw = _rgb_stored_jpeg()
    calls = _spy_alpha(monkeypatch)
    with caplog.at_level(logging.WARNING):
        pre = preprocess_bytes(raw)
        r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "ela.png", tmp_path / "ghost.jpg")
    assert not [rec for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert r.ghost_image_path == tmp_path / "ghost.jpg" and (tmp_path / "ghost.jpg").exists()
    assert calls == [(GHOST_Z_LOW, GHOST_MIN_REGION)]           # DQ 없음 → ghost 만 + 지금 규칙


# 가짜 Pillow 이미지 (info·layer·quantization 만) → _stored_as_rgb·_luma_table 분기 확인용
class _FakeJpeg:
    # Pillow JPEG 이미지 흉내 (layer·quantization·info 만 가짐)
    def __init__(self, layer=None, quantization=None, info=None):
        self.layer = layer
        self.quantization = quantization or {}
        self.info = info or {}


_YCC_LAYER = [(1, 2, 2, 0), (2, 1, 1, 1), (3, 1, 1, 1)]
_TABLE_A = list(range(1, 65))
_TABLE_B = list(range(101, 165))


# 26. RGB 그대로 저장 판별: Adobe transform 0 또는 성분 번호 R·G·B 면 True, 보통 YCbCr·Adobe transform 1 은 False
@pytest.mark.parametrize("fake,expected", [
    (_FakeJpeg(layer=[(82, 1, 1, 0), (71, 1, 1, 0), (66, 1, 1, 0)]), True),
    (_FakeJpeg(layer=_YCC_LAYER, info={"adobe": 100, "adobe_transform": 0}), True),
    (_FakeJpeg(layer=_YCC_LAYER, info={"adobe": 100, "adobe_transform": 1}), False),
    (_FakeJpeg(layer=_YCC_LAYER), False),
    (_FakeJpeg(layer=None), False),
])
def test_stored_as_rgb(fake, expected):
    assert ela_dq._stored_as_rgb(fake) is expected


# 27. 밝기 표 고르기: 첫 성분의 표 번호로 고름 (1 번을 쓰면 1 번 표), 정보가 없거나 이상하면 None
@pytest.mark.parametrize("fake,expected", [
    (_FakeJpeg(layer=_YCC_LAYER, quantization={0: _TABLE_A, 1: _TABLE_B}), _TABLE_A),
    (_FakeJpeg(layer=[(1, 2, 2, 1), (2, 1, 1, 0), (3, 1, 1, 0)], quantization={0: _TABLE_A, 1: _TABLE_B}), _TABLE_B),
    (_FakeJpeg(layer=None, quantization={0: _TABLE_A}), None),
    (_FakeJpeg(layer=[], quantization={0: _TABLE_A}), None),
    (_FakeJpeg(layer=[(1, 2, 2)], quantization={0: _TABLE_A}), None),
    (_FakeJpeg(layer=[(1, 2, 2, 3)], quantization={0: _TABLE_A}), None),
    (_FakeJpeg(layer=_YCC_LAYER, quantization={0: _TABLE_A[:63]}), None),
])
def test_luma_table(fake, expected):
    out = ela_dq._luma_table(fake)
    if expected is None:
        assert out is None
    else:
        np.testing.assert_array_equal(out, np.asarray(expected, np.float64).reshape(8, 8))


# 예전 디코드 방식 (YCbCr 전체 디코드 → 0 번 채널, 표는 quantization[0]) → 새 방식과 값이 같아야 함
def _old_decode_y(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(io.BytesIO(raw)) as im:
        table = im.quantization[0]
        im.draft("YCbCr", im.size)
        plane = im.getchannel(0) if im.mode == "YCbCr" else im
        return np.asarray(plane, dtype=np.uint8), np.asarray(table, np.float64).reshape(8, 8)


# 28. 밝기만 디코드(draft L) = 예전 YCbCr 디코드의 Y 와 픽셀·표까지 같음 (색 샘플링·프로그레시브·흑백, 홀수 크기)
@pytest.mark.parametrize("kwargs,gray", [
    ({}, False), ({"subsampling": 0}, False), ({"subsampling": 1}, False), ({"progressive": True}, False), ({}, True),
])
def test_luma_decode_matches_old(kwargs, gray):
    arr = _host_with_patch(263, 391, 62, 63, slice(32, 96), slice(32, 96))
    if gray:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    raw = _jpeg(arr, 88, **kwargs)
    new = ela_dq._decode_y(raw)
    old = _old_decode_y(raw)
    assert new is not None
    np.testing.assert_array_equal(new[0], old[0])
    np.testing.assert_array_equal(new[1], old[1])


# ── 보류 칸 결합 (ela_ghost.combined_alpha) ─────────────────

# 칸 (r, c) 의 왼쪽 위 픽셀 불투명도
def _cell(alpha: np.ndarray, r: int, c: int) -> int:
    return int(alpha[r * GHOST_BLOCK, c * GHOST_BLOCK])


# 29. 칸별 기준 경계: 보류 칸은 ghost z 3 칠함 / 2.9 안 칠함, 나머지 칸은 결합 4 칠함 / 3.9 안 칠함
#     (각 경우 3×4 = 12칸 덩어리라 덩어리 기준 GHOST_DQ_MIN_REGION(12) 을 채움)
@pytest.mark.parametrize("held,ghost,dq,painted", [
    (True, 3.0, 0.0, True), (True, 2.9, 0.0, False), (True, 2.9, 10.0, False),
    (False, 4.0, 4.0, True), (False, 3.9, 3.9, False), (False, 8.0, 0.0, True), (False, 7.8, 0.0, False),
])
def test_combined_alpha_thresholds(held, ghost, dq, painted):
    g = np.zeros((8, 8), np.float32)
    d = np.zeros((8, 8), np.float32)
    hold = np.zeros((8, 8), bool)
    g[2:5, 2:6], d[2:5, 2:6], hold[2:5, 2:6] = ghost, dq, held
    a = combined_alpha(g, d, hold, 8 * GHOST_BLOCK, 8 * GHOST_BLOCK)
    assert (_cell(a, 3, 3) > 0) == painted
    assert _cell(a, 0, 0) == 0


# 30. 덩어리는 보류 칸·결합 칸을 합쳐서 셈: 보류 6칸(ghost 3) + 결합 6칸(결합 4) 이 붙으면 12칸이라 칠함
#     → 따로 떨어뜨리면 6칸씩이라 둘 다 안 칠함
def test_combined_alpha_joint_region():
    def run(gap: int) -> np.ndarray:
        g = np.zeros((6, 12), np.float32)
        d = np.zeros((6, 12), np.float32)
        hold = np.zeros((6, 12), bool)
        g[1:3, 1:4], hold[1:3, 1:4] = 3.0, True                   # 보류 6칸
        c0 = 4 + gap
        g[1:3, c0:c0 + 3] = d[1:3, c0:c0 + 3] = 4.0               # 결합 6칸
        return combined_alpha(g, d, hold, 6 * GHOST_BLOCK, 12 * GHOST_BLOCK)

    together, apart = run(0), run(2)
    assert _cell(together, 1, 1) > 0 and _cell(together, 1, 4) > 0
    assert not apart.any()


# 30-1. 결합 덩어리 경계 (GHOST_DQ_MIN_REGION = 12): 결합 4 인 칸 11개 덩어리는 안 칠함 / 12개는 칠함
#       → 보류 칸(ghost 기준)도 같은 덩어리 기준 (ghost 만 쓸 때 기준 GHOST_MIN_REGION 8 과 다름)
@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("n,painted", [(11, False), (12, True)])
def test_combined_alpha_region_boundary(held, n, painted):
    assert GHOST_DQ_MIN_REGION == 12
    g = np.zeros((6, 16), np.float32)
    d = np.zeros((6, 16), np.float32)
    hold = np.zeros((6, 16), bool)
    g[2, 1:1 + n] = 3.0 if held else 4.0                      # 한 줄로 이어진 n칸
    d[2, 1:1 + n] = 0.0 if held else 4.0
    hold[2, 1:1 + n] = held
    a = combined_alpha(g, d, hold, 6 * GHOST_BLOCK, 16 * GHOST_BLOCK)
    assert (_cell(a, 2, 1) > 0) == painted
    assert bool(a.any()) == painted


# 31. 불투명도 시작점도 칸마다: 보류 칸 z 3 = GHOST_ALPHA_MIN, 결합 칸 4 = GHOST_ALPHA_MIN, z ≥ 8 = GHOST_ALPHA_MAX
def test_combined_alpha_opacity_per_cell():
    g = np.zeros((4, 8), np.float32)
    d = np.zeros((4, 8), np.float32)
    hold = np.zeros((4, 8), bool)
    g[:, :4], hold[:, :4] = GHOST_Z_LOW, True
    g[:, 4:6] = d[:, 4:6] = GHOST_DQ_Z_LOW
    g[:, 6:] = d[:, 6:] = GHOST_Z_HIGH
    a = combined_alpha(g, d, hold, 4 * GHOST_BLOCK, 8 * GHOST_BLOCK)
    assert _cell(a, 0, 0) == round(GHOST_ALPHA_MIN * 255)
    assert _cell(a, 0, 4) == round(GHOST_ALPHA_MIN * 255)
    assert _cell(a, 0, 7) == round(GHOST_ALPHA_MAX * 255)


# 32. 모든 칸 보류 = ghost 기준(z ≥ 3) + 결합 덩어리 기준(GHOST_DQ_MIN_REGION) 그림 / 보류 없음 = 결합 평균 기준 그림
#     (무작위 지도, NaN·Inf 포함)
#     → 덩어리 8 때는 모든 칸 보류 = ghost 만 쓸 때(3·8) 그림과 같았지만, 12 부터는 덩어리 기준만 다름 (이슈 #70)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_combined_alpha_extremes_match_simple_rules(seed):
    rng = np.random.default_rng(seed)
    g = rng.gamma(1.5, 1.6, (20, 27)).astype(np.float32)
    d = rng.gamma(1.5, 1.6, (20, 27)).astype(np.float32)
    g[3, 4], g[5, 6], d[7, 8] = np.nan, np.inf, -np.inf
    h, w = 20 * GHOST_BLOCK + 7, 27 * GHOST_BLOCK + 3
    np.testing.assert_array_equal(
        combined_alpha(g, np.zeros_like(d), np.ones(g.shape, bool), h, w),
        ghost_alpha(g, h, w, z_low=GHOST_Z_LOW, min_region=GHOST_DQ_MIN_REGION),
    )
    np.testing.assert_array_equal(
        combined_alpha(g, d, np.zeros(g.shape, bool), h, w),
        ghost_alpha(combine_dq(g, d), h, w, z_low=GHOST_DQ_Z_LOW, min_region=GHOST_DQ_MIN_REGION),
    )


# 33. 지도 크기가 다르면 ValueError (보류 표시·DQ 지도 둘 다)
def test_combined_alpha_shape_mismatch():
    z = np.zeros((4, 4), np.float32)
    with pytest.raises(ValueError):
        combined_alpha(z, z, np.zeros((4, 5), bool), 64, 64)
    with pytest.raises(ValueError):
        combined_alpha(z, np.zeros((5, 4), np.float32), np.zeros((4, 4), bool), 64, 64)


# 34. dq_map = (dq_z 와 같은 z, 보류 표시) → 보류 칸 z 는 0, 크기 같음, 계산 안 되면 None
def test_dq_map_matches_dq_z():
    raw = _jpeg(_host_with_patch(384, 384, 64, 65, slice(128, 256), slice(128, 256)), 92)
    out = ela_dq.dq_map(raw)
    assert out is not None
    z, hold = out
    assert hold.dtype == bool and hold.shape == z.shape
    np.testing.assert_array_equal(z, dq_z(raw))
    assert not z[hold].any()
    assert ela_dq.dq_map(b"") is None


# 35. Stage 2: DQ 가 모든 칸을 보류하면 결합 분기(combined_alpha)를 타고,
#     그림 = ghost 기준(z ≥ GHOST_Z_LOW) + 결합 덩어리 기준(GHOST_DQ_MIN_REGION) 으로 ghost 점수만 칠한 것
#     → 결합 분기가 돌려준 불투명도를 같은 ghost 점수의 ghost_alpha(min_region=GHOST_DQ_MIN_REGION) 와 직접 비교
#       (사진의 덩어리 크기와 상관없이 성립, 덩어리 8~11블록 유무에 기대지 않음)
def test_stage2_all_held_equals_ghost_only(tmp_path, monkeypatch):
    raw, _ = _web_spliced_jpeg()
    pre = preprocess_bytes(raw)
    shape = ghost_map(pre.original_rgb, True).shape
    monkeypatch.setattr(s2.ela_dq, "dq_map_status", lambda b: (ela_dq.DQ_OK, (np.zeros(shape, np.float32), np.ones(shape, bool))))
    real_ghost, real_combined = s2.ela_ghost.ghost_alpha, s2.ela_ghost.combined_alpha
    seen = []

    def spy_ghost(*args, **kwargs):
        seen.append("ghost")
        return real_ghost(*args, **kwargs)

    def spy_combined(ghost_z, dq, hold, h, w):
        out = real_combined(ghost_z, dq, hold, h, w)
        seen.append((COMBINED, ghost_z.copy(), h, w, out.copy()))
        return out

    monkeypatch.setattr(s2.ela_ghost, "ghost_alpha", spy_ghost)
    monkeypatch.setattr(s2.ela_ghost, "combined_alpha", spy_combined)
    s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "b.png", tmp_path / "b.jpg")
    assert len(seen) == 1 and seen[0][0] == COMBINED
    _, ghost_z, h, w, alpha = seen[0]
    assert alpha.any()
    np.testing.assert_array_equal(alpha, real_ghost(ghost_z, h, w, z_low=GHOST_Z_LOW, min_region=GHOST_DQ_MIN_REGION))


# ── DQ 흔적 없음 (한 번만 압축, 이슈 #73) ─────────────────

# 36. 상태 나누기: q95 로 한 번만 저장 = 흔적 없음 / 다시 저장한 편집 = 지도 있음 / RGB 그대로·짧은 변 < 64·PNG = 계산 대상 아님
#     / 짧은 변 ≥ 64 지만 8×8 블록이 DQ_MIN_COEFS 개 미만인 작은 사진 = 표본 부족 (편집 유무와 상관없음)
#     → 상태와 상관없이 dq_map 은 예전 반환 형식 그대로 (흔적 없음·대상 아님은 None)
@pytest.mark.parametrize("make,status", [
    (lambda: _jpeg(_texture(384, 512, 0), 95), ela_dq.DQ_NO_TRACE),
    (lambda: _jpeg(_texture(384, 512, 1), 95), ela_dq.DQ_NO_TRACE),
    (lambda: _web_spliced_jpeg()[0], ela_dq.DQ_OK),
    (_rgb_stored_jpeg, ela_dq.DQ_SKIP),
    (lambda: _jpeg(_texture(63, 400, 11), 90), ela_dq.DQ_SKIP),
    (_png, ela_dq.DQ_SKIP),
    (lambda: b"", ela_dq.DQ_SKIP),
    (lambda: _jpeg(_texture(100, 100, 2), 95), ela_dq.DQ_SPARSE),
    (lambda: _jpeg(_host_with_patch(96, 96, 54, 55, slice(16, 48), slice(16, 48)), 92), ela_dq.DQ_SPARSE),
])
def test_dq_map_status(make, status):
    raw = make()
    got, out = ela_dq.dq_map_status(raw)
    assert got == status
    assert (out is not None) == (status == ela_dq.DQ_OK)
    if out is None:
        assert ela_dq.dq_map(raw) is None
    else:
        np.testing.assert_array_equal(ela_dq.dq_map(raw)[0], out[0])


# 37. 한 번만 압축된 깨끗한 JPEG 의 Stage 0 → Stage 2 전체 경로: 흔적 없음 → ghost_alpha·combined_alpha 를 안 부르고
#     그림을 만들지 않음 (이슈 #79, 예전엔 칠한 곳 없는 그림을 저장했음), ELA·FFT 수치는 그대로
def test_stage2_single_save_not_painted(tmp_path, monkeypatch):
    raw = _jpeg(_texture(384, 512, 3), 95)
    assert ela_dq.dq_map_status(raw)[0] == ela_dq.DQ_NO_TRACE
    pre = preprocess_bytes(raw)
    normal = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "a_ela.png")
    calls = _spy_alpha(monkeypatch)
    r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "b_ela.png", tmp_path / "ghost.jpg")
    assert calls == []
    assert r.ghost_image_path is None
    assert not (tmp_path / "ghost.jpg").exists()
    assert _numbers(r) == _numbers(normal)


# 38. 흔적 없음이면 ghost 만으로는 칠했을 사진도 칠하지 않음 (가짜 상태, 조각을 붙인 사진)
#     → _safe_ghost 가 불투명도를 만들기 전에 끝남 → 그림 없음 (이슈 #79, 예전엔 전부 0 인 불투명도를 돌려줬음)
def test_stage2_no_trace_returns_no_image(tmp_path, monkeypatch):
    raw, _ = _web_spliced_jpeg()
    pre = preprocess_bytes(raw)
    score = ghost_map(pre.original_rgb, True)
    h, w = pre.original_rgb.shape[:2]
    assert ghost_alpha(score, h, w).any()                         # ghost 만(3·8)이면 칠함
    monkeypatch.setattr(s2.ela_dq, "dq_map_status", lambda b: (ela_dq.DQ_NO_TRACE, None))
    calls = _spy_alpha(monkeypatch)
    out = s2._safe_ghost(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "ghost.jpg")
    assert out is None
    assert calls == []
    assert not (tmp_path / "ghost.jpg").exists()


# 39. 다시 저장한 편집 사진(q75 바탕 + 조각 → q92)은 지금처럼 결합 기준으로 칠함 (흔적 없음 처리와 무관)
#     → _ghost_alpha_with_dq 는 DQ 결과를 인자로 받음 (이슈 #79, 안에서 다시 계산하지 않음)
def test_stage2_resaved_edit_still_painted(monkeypatch):
    raw, mask = _web_spliced_jpeg()
    assert ela_dq.dq_map_status(raw)[0] == ela_dq.DQ_OK
    pre = preprocess_bytes(raw)
    score = ghost_map(pre.original_rgb, True)
    h, w = pre.original_rgb.shape[:2]
    calls = _spy_alpha(monkeypatch)
    _, dq = s2._safe_dq(pre.raw_bytes)
    out = s2._ghost_alpha_with_dq(score, dq, h, w)
    assert calls == [COMBINED]
    assert (out[mask] > 0).mean() > 0.5


# 40. 표본 부족(작은 JPEG 100×100, 짧은 변 ≥ 64): 흔적 없음이 아니라 DQ_SPARSE → 지금처럼 ghost 단독(3·8)으로 판단
#     → 이 사진은 기준 넘는 칸이 없어 그림을 만들지 않음 (이슈 #79, 예전엔 칠한 곳 없는 그림을 저장했음)
def test_stage2_sparse_small_jpeg_ghost_only(tmp_path, monkeypatch):
    raw = _jpeg(_texture(100, 100, 2), 95)
    assert ela_dq.dq_map_status(raw)[0] == ela_dq.DQ_SPARSE
    calls = _spy_alpha(monkeypatch)
    pre = preprocess_bytes(raw)
    r = s2.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "ela.png", tmp_path / "ghost.jpg")
    assert calls == [(GHOST_Z_LOW, GHOST_MIN_REGION)]
    assert not ghost_alpha(ghost_map(pre.original_rgb, True), *pre.original_rgb.shape[:2]).any()
    assert r.ghost_image_path is None and not (tmp_path / "ghost.jpg").exists()


# 41. _block_scores 의 표본 충분 주파수 수: 흔적 없음 사진은 DQ_MIN_FREQ 이상, 작은 사진은 미만 (상태 나누기의 근거)
def test_block_scores_sample_count():
    for raw, expect_enough in ((_jpeg(_texture(384, 512, 0), 95), True), (_jpeg(_texture(100, 100, 2), 95), False)):
        y, q2 = ela_dq._decode_y(raw)
        scored, enough = ela_dq._block_scores(y, q2)
        assert scored is None
        assert (enough >= ela_dq.DQ_MIN_FREQ) == expect_enough


# 42. 흔적 없음·표본 부족 경계: _block_scores 가 (None, 표본 충분 주파수 수) 를 줄 때
#     DQ_MIN_FREQ − 1 → DQ_SPARSE / DQ_MIN_FREQ (같음) → DQ_NO_TRACE / 그 위 → DQ_NO_TRACE (>= 경계 오류 잡기)
@pytest.mark.parametrize("enough,status", [
    (0, ela_dq.DQ_SPARSE),
    (ela_dq.DQ_MIN_FREQ - 1, ela_dq.DQ_SPARSE),
    (ela_dq.DQ_MIN_FREQ, ela_dq.DQ_NO_TRACE),
    (ela_dq.DQ_N_FREQ, ela_dq.DQ_NO_TRACE),
])
def test_status_boundary(monkeypatch, enough, status):
    monkeypatch.setattr(ela_dq, "_block_scores", lambda y, q2: (None, enough))
    raw = _jpeg(_texture(384, 512, 0), 92)
    assert ela_dq.dq_map_status(raw) == (status, None)
    assert ela_dq.dq_map(raw) is None
