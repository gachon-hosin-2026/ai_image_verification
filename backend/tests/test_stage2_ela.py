# Stage 2 ELA(압축 잔차) 계산·판정 테스트
# 1. numpy·Pillow 로 메모리에서 이미지를 만들고(무작위는 시드 고정) analyze_forensics 에 원본 배열·바이트·mime 을 그대로 넘김
#    → ELA 이미지는 pytest tmp_path(테스트마다 새로 만드는 임시 폴더)에 저장
# 2. 실행: backend 폴더에서 python -m pytest tests/test_stage2_ela.py -q
import io
import math
import struct
import time
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from app.pipeline import stage2_forensics as s2
from app.pipeline.stage2_forensics import (
    DETAIL_ELA_LOCAL,
    DETAIL_ELA_LOSSLESS,
    DETAIL_ELA_LOSSY_WEBP,
    DETAIL_ELA_UNAVAILABLE,
    DETAIL_ELA_UNIFORM,
    ELA_LOCAL_DELTA,
    KIND_JPEG,
    KIND_LOSSLESS,
    KIND_LOSSY_WEBP,
    ForensicsResult,
    analyze_forensics,
)


# 사진 같은 텍스처 만들기
# 1. 부드러운 무늬(sin·cos) + 블러한 노이즈 → 단순 노이즈보다 실제 사진의 잔차 분포에 가까움
# 2. 시드 고정 → 매번 같은 이미지
def _texture(h: int, w: int, seed: int, sigma: float = 1.2, amp: float = 60) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, amp, (h, w, 3)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), sigma)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (128 + 60 * np.sin(xx / 37.0) * np.cos(yy / 23.0))[..., None]
    return np.clip(base + noise, 0, 255).astype(np.uint8)


# 배열 → 이미지 파일 바이트
# 1. 메모리(BytesIO)에서만 저장 → 테스트용 이미지 파일을 저장소에 두지 않음
def _encode(arr: np.ndarray, fmt: str, **kwargs: object) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt, **kwargs)
    return buf.getvalue()


# JPEG 으로 한 번 저장했다가 다시 읽은 배열
# 1. Stage 0 의 original_rgb 와 같은 상태(이미 한 번 압축된 사진) → 실제 업로드와 비슷한 조건
def _jpeg_roundtrip(arr: np.ndarray, quality: int) -> np.ndarray:
    data = _encode(arr, "JPEG", quality=quality)
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


# 저장된 ELA 이미지 크기
# 1. Pillow 의 (가로, 세로) 순서로 돌려줌 → 배열 (세로, 가로) 와 순서가 반대인 점 주의
def _saved_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        return img.size


# 결과 수치가 정상 범위인지 공통 확인
# 1. 모든 수치 유한값(NaN·Inf 없음), 비율 0~1, 평균·표준편차 0~255 → 여러 테스트에서 같이 씀
def _assert_sane(r: ForensicsResult) -> None:
    for name in ("fft_hf_ratio", "fft_slope", "ela_mean", "ela_std", "ela_top5_concentration", "ela_active_area_ratio"):
        assert math.isfinite(getattr(r, name)), name
    assert 0.0 <= r.ela_top5_concentration <= 1.0
    assert 0.0 <= r.ela_active_area_ratio <= 1.0
    assert 0.0 <= r.ela_mean <= 255.0 and 0.0 <= r.ela_std <= 255.0


# 1. 반환 필드 전부 존재(이름·순서) + NaN·Inf 없음 + 비율 0~1
def test_fields_present_and_finite(tmp_path):
    arr = _jpeg_roundtrip(_texture(480, 640, 1), 85)
    r = analyze_forensics(arr, _encode(arr, "JPEG", quality=85), "image/jpeg", tmp_path / "ela.png")
    assert isinstance(r, ForensicsResult)
    names = [f.name for f in fields(ForensicsResult)]
    assert names[:10] == [
        "fft_hf_ratio", "fft_slope", "ela_mean", "ela_std", "ela_top5_concentration",
        "fft_delta", "fft_detail", "ela_delta", "ela_detail", "ela_image_path",
    ]
    assert names[10:] == ["ela_active_area_ratio", "ghost_image_path"]  # 새 필드는 맨 끝에 기본값과 함께
    _assert_sane(r)
    assert r.ela_image_path == tmp_path / "ela.png"
    assert r.ghost_image_path is None  # ghost_out_path 를 안 주면 의심 영역 지도를 만들지 않음


# 2. ELA 이미지 크기 = 입력 크기 (가로형·세로형 둘 다)
@pytest.mark.parametrize("h,w", [(480, 640), (640, 480)])
def test_ela_image_same_size(tmp_path, h, w):
    arr = _texture(h, w, 2)
    out = tmp_path / "ela.png"
    r = analyze_forensics(arr, _encode(arr, "JPEG", quality=90), "image/jpeg", out)
    assert r.ela_detail != DETAIL_ELA_UNAVAILABLE and r.ela_mean > 0  # 실패 경로(검은 이미지)로 통과하지 않게
    assert _saved_size(out) == (w, h)


# 3. 단색 → 잔차 거의 0, concentration·active 0, 예외 없음
def test_solid_color(tmp_path):
    arr = np.full((240, 320, 3), (90, 140, 200), dtype=np.uint8)
    r = analyze_forensics(arr, _encode(arr, "JPEG", quality=90), "image/jpeg", tmp_path / "ela.png")
    _assert_sane(r)
    assert r.ela_mean < 1.0 and r.ela_std < 1.0
    assert r.ela_top5_concentration == 0.0
    assert r.ela_active_area_ratio == 0.0
    assert r.ela_delta == 0


# 4. 너무 작은 이미지 → 예외 없음, "계산 불가", 같은 크기 검은 이미지
@pytest.mark.parametrize("h,w", [(1, 1), (2, 3), (31, 31)])
def test_tiny_images(tmp_path, h, w):
    arr = _texture(h, w, 3) if min(h, w) > 1 else np.zeros((h, w, 3), np.uint8)
    out = tmp_path / "ela.png"
    r = analyze_forensics(arr, _encode(arr, "PNG"), "image/png", out)
    assert r.ela_delta == 0 and r.ela_detail == DETAIL_ELA_UNAVAILABLE
    assert _saved_size(out) == (w, h)


# 4-1. 긴 변 > 65500px (Pillow JPEG 저장 한계) → 재압축 전에 "계산 불가" 로 끝나고 원본 크기 검은 PNG
#      _ela_residual 이 불리면 실패하게 해서, 예외 처리 경로가 아니라 크기 확인 분기에서 끝나는지 확인
def test_over_jpeg_limit(tmp_path, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("65500px 초과 이미지는 재압축 전에 끝나야 함")

    monkeypatch.setattr(s2, "_ela_residual", must_not_run)
    arr = np.full((40, 66000, 3), 120, dtype=np.uint8)  # 짧은 변 ≥ 32 → 65500 분기를 거침
    out = tmp_path / "ela.png"
    r = analyze_forensics(arr, b"\x89PNG\r\n\x1a\n", "image/png", out)
    assert r.ela_delta == 0 and r.ela_detail == DETAIL_ELA_UNAVAILABLE
    assert _saved_size(out) == (66000, 40)
    with Image.open(out) as img:
        assert img.getextrema() == ((0, 0), (0, 0), (0, 0))


# 5. 부분 합성 JPEG → 잔차가 가운데에 몰림 → -10
#    A 를 품질 70 으로 저장·로드(이미 압축된 사진) → 가운데 160×120 에 압축 안 된 텍스처 B 를 붙임
def test_partial_composite_jpeg(tmp_path):
    h, w = 480, 640
    a = _jpeg_roundtrip(_texture(h, w, 10), 70)
    b = _texture(h, w, 11, sigma=0.6, amp=80)
    y0, x0 = h // 2 - 60, w // 2 - 80
    a[y0:y0 + 120, x0:x0 + 160] = b[y0:y0 + 120, x0:x0 + 160]

    r = analyze_forensics(a, _encode(a, "JPEG", quality=95), "image/jpeg", tmp_path / "ela.png")
    _assert_sane(r)
    assert r.ela_top5_concentration >= s2.ELA_LOCAL_CONCENTRATION_MIN
    assert r.ela_active_area_ratio < s2.ELA_LOCAL_ACTIVE_MAX
    assert r.ela_delta == ELA_LOCAL_DELTA
    assert r.ela_detail == DETAIL_ELA_LOCAL


# 6. 한 번 저장한 균일한 JPEG → 감점 없음
def test_uniform_jpeg_no_penalty(tmp_path):
    arr = _jpeg_roundtrip(_texture(480, 640, 12), 85)
    r = analyze_forensics(arr, _encode(arr, "JPEG", quality=85), "image/jpeg", tmp_path / "ela.png")
    assert r.ela_delta == 0
    assert r.ela_detail == DETAIL_ELA_UNIFORM


# 7. _ela_stats 회귀: 상위 5% 가 고르게 퍼짐 → 0 근처 / 한 귀퉁이에 몰림 → 높음
#    ⚠️ 상위 5% 가 모두 0 아닌 픽셀이면 원 하나에 몰려도 약 0.78 이 최대(640×480 실측)라서 기준은 0.7
#    (두 배열 모두 0 아닌 픽셀이 5% 보다 많음)
def test_concentration_regression():
    h, w = 480, 640
    rng = np.random.default_rng(20)
    spread = rng.integers(0, 50, (h, w), dtype=np.uint8)
    spread[rng.random((h, w)) < 0.05] = 220
    assert s2._ela_stats(spread).top5_concentration < 0.2

    yy, xx = np.mgrid[0:h, 0:w]
    corner = np.clip(255 - 0.5 * np.hypot(yy, xx), 0, 255).astype(np.uint8)
    assert s2._ela_stats(corner).top5_concentration > 0.7


# 7-1. 모든 값이 같은(전부 동점) 평평한 배열 → concentration ≈ 0 (동점 위치 때문에 치우치지 않음)
def test_concentration_ties_unbiased():
    flat = np.ones((480, 640), dtype=np.uint8)
    assert s2._ela_stats(flat).top5_concentration < 0.05


# 8. PNG·무손실 WEBP·손실 WEBP → 형식별 문구, 점수 0
#    (손실 WEBP 의 "VP8 " 을 실제로 찾아냈는지는 15·15-1 의 손으로 만든 바이트가 확인)
@pytest.mark.parametrize(
    "fmt,kwargs,mime,kind,detail",
    [
        ("PNG", {}, "image/png", KIND_LOSSLESS, DETAIL_ELA_LOSSLESS),
        ("WEBP", {"lossless": True}, "image/webp", KIND_LOSSLESS, DETAIL_ELA_LOSSLESS),
        ("WEBP", {"quality": 80}, "image/webp", KIND_LOSSY_WEBP, DETAIL_ELA_LOSSY_WEBP),
    ],
)
def test_formats(tmp_path, fmt, kwargs, mime, kind, detail):
    arr = _texture(240, 320, 30)
    raw = _encode(arr, fmt, **kwargs)
    assert s2._source_kind(raw, mime) == kind
    r = analyze_forensics(arr, raw, mime, tmp_path / "ela.png")
    assert r.ela_delta == 0 and r.ela_detail == detail
    _assert_sane(r)


# 8-1. _source_kind: JPEG 시그니처, 확장형(VP8X) WEBP, RIFF 길이 조작·잘린 바이트에도 예외 없음
#      (Pillow 로 만든 VP8X 손실 WEBP 는 "못 찾음" 기본값과 결과가 같아서, 실제 청크 따라가기 확인은 15·15-1 이 함)
def test_source_kind_edge_cases():
    arr = _texture(64, 64, 31)
    assert s2._source_kind(_encode(arr, "JPEG"), "image/png") == KIND_JPEG  # 시그니처 우선

    rgba = np.dstack([arr, np.full((64, 64), 128, np.uint8)])
    vp8x = _encode(rgba, "WEBP", quality=80)
    assert vp8x[12:16] == b"VP8X"
    assert s2._source_kind(vp8x, "image/webp") == KIND_LOSSY_WEBP

    lossless = bytearray(_encode(arr, "WEBP", lossless=True))
    lossless[4:8] = b"\xff\xff\xff\xff"  # RIFF 전체 길이 조작
    assert s2._source_kind(bytes(lossless), "image/webp") == KIND_LOSSLESS

    broken = b"RIFF\x10\x00\x00\x00WEBPABCD\xff\xff\xff\xff"  # 첫 청크 길이가 파일 밖
    assert s2._source_kind(broken, "image/webp") == KIND_LOSSY_WEBP
    for raw in (b"", b"RIFF", b"RIFF\x00\x00\x00\x00WEBP", b"\x00" * 3):
        s2._source_kind(raw, "image/webp")
    assert s2._source_kind(b"", "image/jpeg") == KIND_JPEG


# 9. 입력 배열을 바꾸지 않음
def test_input_not_modified(tmp_path):
    arr = _texture(240, 320, 40)
    before = arr.copy()
    analyze_forensics(arr, _encode(arr, "JPEG", quality=90), "image/jpeg", tmp_path / "ela.png")
    assert np.array_equal(arr, before)


# 10. 큰 이미지(8000×6000, 48MP) → 예외 없이 끝남 (CI 가 느려도 안 깨지게 30초)
def test_large_image(tmp_path):
    rng = np.random.default_rng(50)
    arr = rng.integers(0, 256, (6000, 8000, 3), dtype=np.uint8)
    out = tmp_path / "ela.png"
    start = time.perf_counter()
    r = analyze_forensics(arr, b"\xff\xd8\xff", "image/jpeg", out)
    elapsed = time.perf_counter() - start
    _assert_sane(r)
    assert r.ela_detail != DETAIL_ELA_UNAVAILABLE and r.ela_mean > 0  # 실패 경로(검은 이미지)로 통과하지 않게
    assert elapsed < 30, elapsed
    assert _saved_size(out) == (8000, 6000)


# 11. _compute_ela 가 예외를 내도 analyze_forensics 는 중립 결과 + 검은 이미지
def test_compute_ela_exception(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("테스트용 오류")

    monkeypatch.setattr(s2, "_compute_ela", boom)
    arr = _texture(100, 120, 60)
    out = tmp_path / "ela.png"
    r = analyze_forensics(arr, _encode(arr, "JPEG"), "image/jpeg", out)
    assert isinstance(r, ForensicsResult)
    assert r.ela_delta == 0 and r.ela_detail == DETAIL_ELA_UNAVAILABLE
    assert _saved_size(out) == (120, 100)


# ── 0 배경·저장 실패·WEBP 청크·디코더 일치 ──────────────────

# 12. 0 배경 + 2% 패치 → 0 픽셀이 끼어들지 않아 몰림으로 판정 → -10
def test_small_patch_on_zero_background():
    h, w = 480, 640
    gray = np.zeros((h, w), dtype=np.uint8)
    side = int(math.sqrt(h * w * 0.02))  # 약 78×78 = 2%
    gray[100:100 + side, 400:400 + side] = 50
    stats = s2._ela_stats(gray)
    assert stats.top5_concentration >= s2.ELA_LOCAL_CONCENTRATION_MIN
    assert stats.active_area_ratio < s2.ELA_LOCAL_ACTIVE_MAX
    assert s2._ela_verdict(KIND_JPEG, stats) == (ELA_LOCAL_DELTA, DETAIL_ELA_LOCAL)


# 13. 0 배경 + 0.1% 미만 점들이 한곳에 → 신호가 너무 적어 concentration 0, 감점 없음
def test_tiny_signal_not_penalized():
    h, w = 480, 640
    gray = np.zeros((h, w), dtype=np.uint8)
    gray[200:215, 300:315] = 80  # 225 픽셀 ≈ 0.07%
    assert 225 < h * w * s2.ELA_MIN_SIGNAL_FRACTION
    stats = s2._ela_stats(gray)
    assert stats.top5_concentration == 0.0
    assert s2._ela_verdict(KIND_JPEG, stats)[0] == 0


# 14. ELA 이미지 저장이 실패해도 같은 크기 검은 PNG 가 남음
def test_save_failure_leaves_blank(tmp_path, monkeypatch):
    monkeypatch.setattr(s2, "_save_ela_image", lambda diff, path, orientation=1: False)
    arr = _texture(120, 160, 70)
    out = tmp_path / "ela.png"
    r = analyze_forensics(arr, _encode(arr, "JPEG", quality=90), "image/jpeg", out)
    assert r.ela_detail != DETAIL_ELA_UNAVAILABLE  # 수치 계산은 그대로
    assert _saved_size(out) == (160, 120)
    with Image.open(out) as img:
        assert img.getextrema() == ((0, 0), (0, 0), (0, 0))


# WEBP 청크 하나 만들기
# 1. 타입(4) + 길이(4, 리틀엔디언) + 데이터 + (길이가 홀수면 패딩 1바이트) → 실제 WEBP 와 같은 규칙
def _chunk(ctype: bytes, data: bytes) -> bytes:
    return ctype + struct.pack("<I", len(data)) + data + (b"\x00" if len(data) & 1 else b"")


# 손으로 만든 WEBP 바이트
# 1. "RIFF" + 전체 길이 + "WEBP" + 청크들 → 원하는 청크 순서를 그대로 만들 수 있음
def _riff(*chunks: bytes) -> bytes:
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


# 15. VP8X + 홀수 길이 junk 청크(패딩 1바이트) + 이미지 청크 → 청크를 실제로 따라가야만 맞힘
#     (패딩을 무시하면 1바이트 어긋나 VP8L 을 못 찾고 기본값 lossy_webp 가 나와서 실패함)
def test_handmade_webp_chunks():
    head = _chunk(b"VP8X", b"\x00" * 10) + _chunk(b"JUNK", b"abc")
    assert s2._source_kind(_riff(head, _chunk(b"VP8L", b"\x2f" + b"\x00" * 8)), "image/webp") == KIND_LOSSLESS
    assert s2._source_kind(_riff(head, _chunk(b"VP8 ", b"\x00" * 10)), "image/webp") == KIND_LOSSY_WEBP


# 15-1. 손으로 만든 애니메이션 WEBP: ANMF 안쪽 청크를 실제로 찾아서 판별하는지
#       ANMF 뒤에 반대 형식 청크를 일부러 둠 → ANMF 를 통째로 건너뛰면 뒤 청크 결과가 나와서 실패함
def test_handmade_animated_webp():
    head = _chunk(b"VP8X", b"\x00" * 10) + _chunk(b"ANIM", b"\x00" * 6)
    frame_header = b"\x00" * 16

    lossy_frame = _chunk(b"ANMF", frame_header + _chunk(b"VP8 ", b"\x00" * 10))
    assert s2._source_kind(_riff(head, lossy_frame, _chunk(b"VP8L", b"\x2f" + b"\x00" * 8)), "image/webp") == KIND_LOSSY_WEBP

    lossless_frame = _chunk(b"ANMF", frame_header + _chunk(b"VP8L", b"\x2f" + b"\x00" * 8))
    assert s2._source_kind(_riff(head, lossless_frame, _chunk(b"VP8 ", b"\x00" * 10)), "image/webp") == KIND_LOSSLESS


# 16. cv2 로 다시 읽은 결과 = Pillow 로 다시 읽은 결과 (픽셀 하나까지) → 피처 값이 바뀌지 않음
#     ⚠️ CI 등에서 Pillow·OpenCV 버전이 달라 이 테스트만 깨지면, 라이브러리 차이로 ELA 피처 값이 달라졌다는 뜻
#        → 결과를 확인하고 버전 고정을 검토할 것 (확인한 버전: Pillow libjpeg-turbo 3.2.0 / OpenCV 5.1.0)
@pytest.mark.parametrize("seed,h,w", [(1, 480, 640), (2, 640, 480), (3, 33, 47), (4, 240, 320)])
def test_decode_matches_pillow(seed, h, w):
    arr = _texture(h, w, seed)
    buf = io.BytesIO()
    s2._encode_jpeg(arr, buf)
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as img:
        expected = np.asarray(img.convert("RGB"))
    assert np.array_equal(s2._decode_jpeg(data), expected)


# 17. Pillow 로 만든 애니메이션 WEBP → ANMF 프레임 안쪽 청크로 형식 판별
#     (무손실 쪽이 실제 확인, 손실 쪽은 기본값과 같아서 15-1 이 따로 확인)
@pytest.mark.parametrize("kwargs,kind", [({"lossless": True}, KIND_LOSSLESS), ({"quality": 80}, KIND_LOSSY_WEBP)])
def test_animated_webp(kwargs, kind):
    frames = [Image.fromarray(_texture(64, 64, s)) for s in (80, 81)]
    buf = io.BytesIO()
    frames[0].save(buf, format="WEBP", save_all=True, append_images=frames[1:], duration=100, **kwargs)
    raw = buf.getvalue()
    assert b"ANMF" in raw
    assert s2._source_kind(raw, "image/webp") == kind


# 18. mime "image/jpg" 도 jpeg 로 인정
def test_mime_jpg_alias():
    assert s2._source_kind(b"", "image/jpg") == KIND_JPEG


# 19. ELA 이미지 표시: 고정 배율(잔차 × 20, 255 에서 멈춤) → 사진마다 다르게 늘리지 않음
#     (표시용이라 ela_mean 등 수치는 이 배율과 상관없음 → 수치 테스트는 그대로)
def test_ela_image_fixed_gain(tmp_path):
    values = np.array([0, 1, 5, 12, 13, 200], dtype=np.uint8)
    diff = np.repeat(values[None, :, None], 3, axis=2).copy()  # (1, 6, 3)
    out = tmp_path / "ela.png"
    assert s2._save_ela_image(diff, out)
    with Image.open(out) as img:
        saved = np.asarray(img.convert("RGB"))[0, :, 0]
    expected = np.minimum(values.astype(int) * s2.ELA_DISPLAY_GAIN, 255)
    assert saved.tolist() == expected.tolist()  # [0, 20, 100, 240, 255, 255]


# ── EXIF 방향과 ELA (ELA 는 파일에 저장된 방향으로 계산) ─────────

# Orientation 태그만 다른 같은 JPEG 바이트
# 1. 픽셀·압축 데이터는 같고 EXIF 방향 값만 바꿈 → 휴대폰 세로 사진과 같은 상태
def _jpeg_with_orientation(arr: np.ndarray, orientation: int) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    return _encode(arr, "JPEG", quality=90, exif=exif.tobytes())


# 20. 방향 변환 표가 Pillow Transpose(= Stage 0 의 exif_transpose)와 픽셀까지 같고, 저장 방향 변환은 그 반대
@pytest.mark.parametrize("orientation", range(2, 9))
def test_orientation_tables_match_pillow(orientation):
    from PIL import ImageOps

    arr = _texture(37, 53, seed=orientation)  # 가로·세로가 다르고 8 의 배수가 아닌 크기 → 뒤집힘·전치를 구분
    exif = Image.Exif()
    exif[0x0112] = orientation
    img = Image.fromarray(arr)
    img.info["exif"] = exif.tobytes()
    img.getexif()[0x0112] = orientation
    expected = np.asarray(ImageOps.exif_transpose(img))
    shown = s2._TO_DISPLAY[orientation](arr)
    assert np.array_equal(shown, expected)
    assert np.array_equal(s2._TO_STORED[orientation](shown), arr)


# 21. 같은 JPEG 에 방향 1~8 → Stage 0 → analyze_forensics
#     ELA 수치 4개·판정은 방향 1 과 완전히 같고, ELA 이미지는 각 방향으로 돌린 original_rgb 와 크기·방향이 같음
#     (예전에는 돌린 픽셀로 재압축해서 90도 회전 시 수치가 달라졌음)
@pytest.mark.parametrize("orientation", range(1, 9))
def test_ela_same_for_every_orientation(tmp_path, orientation):
    from app.pipeline.stage0_preprocess import preprocess_bytes

    arr = _texture(300, 404, seed=21)  # 404 = 8 의 배수가 아님 → 회전 후 블록 격자가 어긋나는 경우까지 포함
    results = {}
    for o in (1, orientation):
        pre = preprocess_bytes(_jpeg_with_orientation(arr, o))
        r = analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / f"ela_{o}.png")
        with Image.open(r.ela_image_path) as img:
            ela_img = np.asarray(img.convert("RGB"))
        assert ela_img.shape == pre.original_rgb.shape
        results[o] = (r, ela_img)

    (r1, ela1), (ro, elao) = results[1], results[orientation]
    for name in ("ela_mean", "ela_std", "ela_top5_concentration", "ela_active_area_ratio", "ela_delta", "ela_detail"):
        assert getattr(ro, name) == getattr(r1, name), name
    assert np.array_equal(elao, s2._TO_DISPLAY[orientation](ela1) if orientation != 1 else ela1)
    if orientation == 6:
        assert np.array_equal(elao, np.rot90(ela1, k=-1))  # 6 = 시계 방향 90도


# 22. 저장 방향 읽기: 태그 없음·깨진 바이트·PNG(eXIf 없음) → 1 / 태그 있음 → 그 값
def test_stored_orientation():
    arr = _texture(40, 48, seed=22)
    assert s2._stored_orientation(_encode(arr, "JPEG", quality=90)) == 1
    assert s2._stored_orientation(_jpeg_with_orientation(arr, 6)) == 6
    assert s2._stored_orientation(b"not an image") == 1
    assert s2._stored_orientation(_encode(arr, "PNG")) == 1
