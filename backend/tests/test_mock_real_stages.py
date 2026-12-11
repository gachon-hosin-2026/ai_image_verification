# Mock 모드에서 구현된 단계(Stage 1 EXIF·Stage 2 FFT·ELA)가 진짜로 계산되는지 확인하는 테스트
# 1. conftest 의 client(Mock 모드·캐시 꺼짐)로 메모리에서 만든 JPEG 를 실제 API 로 분석 → 응답·저장된 ELA 이미지를 확인
#    → 점수는 Mock 그대로지만 EXIF·FFT·ELA 줄, 수치, ELA 이미지는 Stage 1·2 를 직접 부른 결과와 같아야 함
# 2. 실행: backend 폴더에서 python -m pytest tests/test_mock_real_stages.py -q
import io

import cv2
import numpy as np
import pytest
from PIL import Image

from app.pipeline import ela_dq, stage1_metadata, stage2_forensics
from app.pipeline.orchestrator import DETAIL_DL_NOT_READY, DISPLAY_MAX_SIDE
from app.pipeline.stage0_preprocess import preprocess_bytes
from app.pipeline.stage2_forensics import (
    DETAIL_ELA_LOCAL,
    DETAIL_ELA_UNAVAILABLE,
    DETAIL_ELA_UNIFORM,
)

# 테스트 이미지 크기와 EXIF 태그 번호
# 1. 가로 1200 은 DISPLAY_MAX_SIDE(1024) 보다 큼 → 가짜 ELA(1024 로 줄임)와 진짜 ELA(원본 크기)를 크기로 구분할 수 있음
W, H = 1200, 900
TAG_ORIENTATION, TAG_MAKE, TAG_MODEL, EXIF_IFD, TAG_EXPOSURE, TAG_ISO = 0x0112, 0x010F, 0x0110, 0x8769, 0x829A, 0x8827


# 사진 같은 텍스처 (시드 고정)
# 1. 블러한 노이즈 → JPEG 잔차가 0 이 아니라 ELA 수치가 의미 있게 나옴
def _texture(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(128, 50, (H, W, 3)).astype(np.float32), (0, 0), 1.2)
    return np.clip(noise, 0, 255).astype(np.uint8)


# 텍스처 JPEG 바이트 (EXIF 선택)
# 1. camera=True 면 Make·Model·노출 정보 → Stage 1 이 +1(카메라 정보) 로 판정 / orientation 을 주면 방향 태그도 넣음
def _jpeg(seed: int, camera: bool = False, orientation: int | None = None) -> bytes:
    exif = Image.Exif()
    if camera:
        exif[TAG_MAKE] = "Canon"
        exif[TAG_MODEL] = "Canon EOS R5"
        ifd = exif.get_ifd(EXIF_IFD)
        ifd[TAG_EXPOSURE] = 1 / 125
        ifd[TAG_ISO] = 100
    if orientation is not None:
        exif[TAG_ORIENTATION] = orientation
    buf = io.BytesIO()
    Image.fromarray(_texture(seed)).save(buf, format="JPEG", quality=90, exif=exif.tobytes())
    return buf.getvalue()


# 이미지를 API 로 분석 → 응답 JSON
def _analyze(client, auth, data: bytes) -> dict:
    r = client.post("/api/v1/analyze/image", headers=auth, files={"file": ("t.jpg", data, "image/jpeg")})
    assert r.status_code == 200, r.text
    return r.json()


# 응답의 이미지 주소 → Pillow 이미지 크기 (가로, 세로)
def _image_size(client, url: str) -> tuple[int, int]:
    r = client.get(url)
    assert r.status_code == 200
    with Image.open(io.BytesIO(r.content)) as img:
        return img.size


# 내역서 줄 찾기 (factor 이름으로)
def _row(d: dict, factor: str) -> dict:
    return next(b for b in d["breakdown"] if b["factor"] == factor)


# 1. 진짜 ELA 이미지가 저장됨: 원본 크기 그대로(가짜는 1024 로 줄임) + 실제 ELA 판정 문구
def test_real_ela_image(client, auth):
    d = _analyze(client, auth, _jpeg(1))
    assert _image_size(client, d["visual_artifacts"]["ela_url"]) == (W, H)
    assert W > DISPLAY_MAX_SIDE
    assert _row(d, "ELA 압축 잔차")["detail"] in (DETAIL_ELA_UNIFORM, DETAIL_ELA_LOCAL)
    assert _row(d, "ELA 압축 잔차")["detail"] != DETAIL_ELA_UNAVAILABLE
    assert d["metrics"]["ela_mean"] > 0


# 2. EXIF 줄·meta_status_code = Stage 1 을 직접 부른 결과 (카메라 EXIF 있음 / 없음 둘 다)
@pytest.mark.parametrize("camera,expected_code", [(True, 1), (False, 0)])
def test_exif_row_matches_stage1(client, auth, camera, expected_code):
    raw = _jpeg(2, camera=camera)
    with Image.open(io.BytesIO(raw)) as img:
        meta = stage1_metadata.analyze_metadata(raw, img.info.get("exif"), "image/jpeg")
    assert meta.status_code == expected_code  # 테스트 이미지가 의도한 판정을 받는지 먼저 확인

    d = _analyze(client, auth, raw)
    row = _row(d, "EXIF 메타데이터")
    assert (row["delta"], row["detail"]) == (meta.score_delta, meta.detail)
    assert d["metrics"]["meta_status_code"] == meta.status_code


# 3. 딥러닝 줄은 0점 + "기능 구현 안됨", 줄 순서·이름은 그대로
def test_dl_row_not_ready(client, auth):
    d = _analyze(client, auth, _jpeg(3))
    assert [b["factor"] for b in d["breakdown"]] == ["딥러닝 시각 패턴 분석", "FFT 고주파 스펙트럼", "ELA 압축 잔차", "EXIF 메타데이터"]
    dl = d["breakdown"][0]
    assert (dl["delta"], dl["detail"]) == (0, DETAIL_DL_NOT_READY)
    assert d["authenticity_score"] == 38  # 점수는 Mock(fixed) 그대로


# 4. /health 의 stages: 딥러닝 모델을 안 불러온 Mock 서버(MOCK_STAGE3=false) → dl 만 False, 나머지는 구현 완료
def test_health_stages(client):
    stages = client.get("/health").json()["stages"]
    assert stages == {"dl": False, "fft": True, "ela": True, "exif": True}


# 5. 세로 사진(Orientation 6) → ELA 이미지도 세로 (Stage 0 회전 보정이 이어짐)
def test_portrait_ela_image(client, auth):
    d = _analyze(client, auth, _jpeg(4, orientation=6))
    assert _image_size(client, d["visual_artifacts"]["ela_url"]) == (H, W)


# 6. FFT 줄·수치 = Stage 2 를 직접 부른 결과 (Mock 고정값 0.142·-1.85 가 아님)
def test_fft_row_matches_stage2(client, auth, tmp_path):
    raw = _jpeg(5)
    pre = preprocess_bytes(raw)
    direct = stage2_forensics.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp_path / "ela.png")

    d = _analyze(client, auth, raw)
    row = _row(d, "FFT 고주파 스펙트럼")
    assert (row["delta"], row["detail"]) == (direct.fft_delta, direct.fft_detail)
    assert d["metrics"]["fft_hf_ratio"] == direct.fft_hf_ratio
    assert d["metrics"]["fft_slope"] == direct.fft_slope
    assert (d["metrics"]["fft_hf_ratio"], d["metrics"]["fft_slope"]) != (0.142, -1.85)


# 칠할 곳이 있는 편집 JPEG: q75 로 저장된 바탕 + 압축 안 한 다른 텍스처 조각(16 배수 정렬) → q92 저장 (방향 태그 선택)
# 1. 다시 저장한 사진이라 DQ 무늬가 있음 → 결합 기준으로 조각이 칠해짐 (test_ela_dq 의 _web_spliced_jpeg 와 같은 방식)
def _edited_jpeg(orientation: int | None = None) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_texture(6)).save(buf, format="JPEG", quality=75)
    host = np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    host[192:448, 320:576] = _texture(16)[192:448, 320:576]
    exif = Image.Exif()
    if orientation is not None:
        exif[TAG_ORIENTATION] = orientation
    out = io.BytesIO()
    Image.fromarray(host).save(out, format="JPEG", quality=92, exif=exif.tobytes())
    return out.getvalue()


# 7. 의심 영역 지도(ghost): 칠할 곳이 있는 JPEG → ghost_url 있음 + 원본과 같은 크기 / 세로 사진 → 세로 크기 (Mock 경로)
@pytest.mark.parametrize("orientation,size", [(None, (W, H)), (6, (H, W))])
def test_ghost_image(client, auth, orientation, size):
    d = _analyze(client, auth, _edited_jpeg(orientation=orientation))
    url = d["visual_artifacts"]["ghost_url"]
    assert url is not None and url.endswith("_ghost.jpg")
    assert _image_size(client, url) == size
    assert _image_size(client, d["visual_artifacts"]["ela_url"]) == size  # ELA 이미지와 겹침이 맞음


# 7-1. 칠할 곳이 없는 JPEG(텍스처를 q90 으로 한 번 저장 → DQ 무늬는 있지만(DQ_OK) 결합 기준을 넘는 칸 없음)
#      → ghost_url None (이슈 #79), ELA 주소는 그대로
def test_ghost_none_when_nothing_to_paint(client, auth):
    raw = _jpeg(6)
    assert ela_dq.dq_map_status(raw)[0] == ela_dq.DQ_OK
    d = _analyze(client, auth, raw)
    assert d["visual_artifacts"]["ghost_url"] is None
    assert _image_size(client, d["visual_artifacts"]["ela_url"]) == (W, H)


# 7-2. DQ 흔적 없음 JPEG(텍스처를 q95 로 한 번만 저장) → ghost 점수 전에 끝남 → API 응답 ghost_url None (이슈 #79)
def test_ghost_none_when_no_dq_trace(client, auth):
    buf = io.BytesIO()
    Image.fromarray(_texture(6)).save(buf, format="JPEG", quality=95)
    raw = buf.getvalue()
    assert ela_dq.dq_map_status(raw)[0] == ela_dq.DQ_NO_TRACE
    d = _analyze(client, auth, raw)
    assert d["visual_artifacts"]["ghost_url"] is None
    assert _image_size(client, d["visual_artifacts"]["ela_url"]) == (W, H)


# 8. PNG 업로드 → ghost_url 은 None (JPEG 저장 흔적이 없어 계산 안 함), 나머지 이미지 주소는 그대로
def test_ghost_none_for_png(client, auth):
    buf = io.BytesIO()
    Image.fromarray(_texture(7)).save(buf, format="PNG")
    r = client.post("/api/v1/analyze/image", headers=auth, files={"file": ("t.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200, r.text
    va = r.json()["visual_artifacts"]
    assert va["ghost_url"] is None
    assert _image_size(client, va["ela_url"]) == (W, H)
