# Stage 2 — 2단계 FFT 테스트 (_compute_fft)
# 1. 극단 이미지(단색·아주 작은 이미지)는 "계산 불가" 중립, 여러 크기·투명 PNG 에서 NaN·Inf 없음
# 2. 값의 성질: 백색 노이즈는 기울기 약 0·고주파 비율 약 0.51, 1/f 노이즈(자연 사진과 비슷)는 기울기 약 -2, 흐리면 둘 다 내려감
# 3. 큰 이미지는 가운데 1024 만 사용, 입력 배열을 바꾸지 않음, 같은 입력이면 같은 결과
# 4. 내역서: 고주파 비율이 강한 기준 이상이면 -5, 약한 기준 이상이면 -3, 아니면 0 (특이점 없음)
# 5. analyze_forensics 에 연결돼서 FFT 값이 채워지는지, 이상한 입력은 _safe_fft 가 중립으로 처리하는지
# 6. 실행: backend 폴더에서 pytest tests/test_stage2_fft.py
import io
import math

import cv2
import numpy as np
import pytest
from PIL import Image

from app.pipeline.stage0_preprocess import preprocess_bytes
from app.pipeline.stage2_forensics import (
    DETAIL_FFT_NORMAL,
    DETAIL_FFT_SUSPECT,
    DETAIL_FFT_UNAVAILABLE,
    DETAIL_FFT_WEAK,
    FFT_CROP_SIZE,
    FFT_SUSPECT_DELTA,
    FFT_SUSPECT_HF_MIN,
    FFT_WEAK_DELTA,
    FFT_WEAK_HF_MIN,
    FftOutcome,
    _compute_fft,
    _fft_verdict,
    analyze_forensics,
)


# 무작위 RGB 이미지 (백색 노이즈: 모든 주파수에 에너지가 고르게 퍼져 있음)
def _noise(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


# 1/f 노이즈 (진폭 ∝ 1/f → 에너지 ∝ 1/f² → 기울기 약 -2). 자연 사진과 비슷한 주파수 분포
def _pink_noise(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    freq = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :])
    freq[0, 0] = 1.0
    spectrum = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / freq
    spectrum[0, 0] = 0
    img = np.real(np.fft.ifft2(spectrum))
    gray = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
    return np.stack([gray] * 3, axis=-1)


# FFT 결과 값이 모두 정상 범위인지 확인
def _assert_valid(out: FftOutcome) -> None:
    assert math.isfinite(out.hf_ratio) and math.isfinite(out.slope)
    assert 0.0 <= out.hf_ratio <= 1.0


# ── 극단 이미지 ──
def test_uniform_image_is_unavailable():
    out = _compute_fft(np.full((256, 256, 3), 128, dtype=np.uint8))
    assert out == FftOutcome(hf_ratio=0.0, slope=0.0, delta=0, detail=DETAIL_FFT_UNAVAILABLE)


# 너무 작은 이미지 → 분석 불가
@pytest.mark.parametrize("h, w", [(1, 1), (4, 4), (31, 500)])
def test_too_small_is_unavailable(h, w):
    out = _compute_fft(_noise(h, w))
    assert (out.hf_ratio, out.slope, out.detail) == (0.0, 0.0, DETAIL_FFT_UNAVAILABLE)


# 여러 크기에서 값이 유한하고 범위 안
@pytest.mark.parametrize("h, w", [(32, 32), (100, 100), (300, 700), (2000, 1500)])
def test_values_are_finite_and_in_range(h, w):
    _assert_valid(_compute_fft(_noise(h, w)))


# 투명 PNG 도 Stage 0 을 거쳐 정상 분석
def test_transparent_png_through_stage0():
    # 가운데만 불투명한 빨간 사각형, 나머지는 완전 투명 → Stage 0 이 RGB 로 바꿔서 넘겨 줌
    rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    rgba[32:96, 32:96] = [255, 0, 0, 255]
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    _assert_valid(_compute_fft(preprocess_bytes(buf.getvalue()).original_rgb))


# ── 값의 성질 ──
def test_white_noise_is_flat():
    out = _compute_fft(_noise(512, 512))
    assert abs(out.slope) < 0.3
    # 에너지가 고르게 퍼져 있으면 바깥 30% 반경이 차지하는 면적 비율(약 0.51)과 같아야 함
    assert 0.45 < out.hf_ratio < 0.57


# 핑크 노이즈의 주파수 기울기 ≈ -2 (자연 사진과 비슷)
def test_pink_noise_slope_is_about_minus_two():
    assert -2.4 < _compute_fft(_pink_noise(256)).slope < -1.6


# 흐리게 하면 고주파 비율·기울기가 내려감
def test_blur_lowers_hf_ratio_and_slope():
    sharp = _noise(512, 512)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 2)
    s, b = _compute_fft(sharp), _compute_fft(blurred)
    assert b.hf_ratio < s.hf_ratio
    assert b.slope < s.slope


# ── 자르기·입력 보존·재현성 ──
def test_large_image_uses_center_crop():
    big = _noise(2000, 1500)
    top, left = (2000 - FFT_CROP_SIZE) // 2, (1500 - FFT_CROP_SIZE) // 2
    center = big[top : top + FFT_CROP_SIZE, left : left + FFT_CROP_SIZE]
    assert _compute_fft(big) == _compute_fft(center)


# 입력 배열을 바꾸지 않음
def test_input_is_not_modified():
    img = _noise(256, 256)
    before = img.copy()
    _compute_fft(img)
    assert np.array_equal(img, before)


# 같은 입력 → 같은 결과
def test_same_input_same_output():
    img = _noise(300, 400)
    assert _compute_fft(img) == _compute_fft(img)


# ── 내역서 ──
def test_verdict_suspect_when_hf_high():
    assert _fft_verdict(FFT_SUSPECT_HF_MIN) == (FFT_SUSPECT_DELTA, DETAIL_FFT_SUSPECT)
    assert _fft_verdict(0.5) == (FFT_SUSPECT_DELTA, DETAIL_FFT_SUSPECT)


# 두 기준 사이 값 → 약한 의심
def test_verdict_weak_between_thresholds():
    assert _fft_verdict(FFT_WEAK_HF_MIN) == (FFT_WEAK_DELTA, DETAIL_FFT_WEAK)
    assert _fft_verdict(FFT_SUSPECT_HF_MIN - 0.001) == (FFT_WEAK_DELTA, DETAIL_FFT_WEAK)


# 고주파 비율이 낮으면 → 정상
def test_verdict_normal_when_hf_low():
    assert _fft_verdict(FFT_WEAK_HF_MIN - 0.001) == (0, DETAIL_FFT_NORMAL)
    assert _fft_verdict(0.0) == (0, DETAIL_FFT_NORMAL)


# 판정 기준 값의 순서가 맞음
def test_tiers_are_ordered():
    # 강한 기준이 약한 기준보다 높고 감점도 더 커야 단계가 의미 있음
    assert 0 < FFT_WEAK_HF_MIN < FFT_SUSPECT_HF_MIN < 1
    assert FFT_SUSPECT_DELTA < FFT_WEAK_DELTA < 0


# 판정에 따라 가감점이 정해짐
def test_delta_follows_verdict():
    # 백색 노이즈(고주파 많음) → 감점 / 많이 흐린 이미지(고주파 적음) → 0
    noisy = _compute_fft(_noise(256, 256))
    smooth = _compute_fft(cv2.GaussianBlur(_noise(256, 256), (0, 0), 4))
    assert (noisy.delta, noisy.detail) == (FFT_SUSPECT_DELTA, DETAIL_FFT_SUSPECT)
    assert (smooth.delta, smooth.detail) == (0, DETAIL_FFT_NORMAL)


# ── analyze_forensics 연결 ──
def test_connected_to_analyze_forensics(tmp_path):
    arr = _noise(240, 320)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    r = analyze_forensics(arr, buf.getvalue(), "image/jpeg", tmp_path / "ela.png")
    expected = _compute_fft(arr)
    assert (r.fft_hf_ratio, r.fft_slope, r.fft_delta, r.fft_detail) == (
        expected.hf_ratio, expected.slope, expected.delta, expected.detail,
    )


# 이상한 입력 → 오류 대신 중립 결과
def test_bad_input_is_neutral_through_safe_fft(tmp_path):
    # 흑백 2차원 배열은 cv2.cvtColor 가 예외를 냄 → _safe_fft 가 잡아서 중립
    gray = _noise(64, 64)[:, :, 0]
    r = analyze_forensics(gray, b"", "image/png", tmp_path / "ela.png")
    assert (r.fft_hf_ratio, r.fft_slope, r.fft_delta) == (0.0, 0.0, 0)
