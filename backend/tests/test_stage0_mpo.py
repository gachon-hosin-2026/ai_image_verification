# MPO(JPEG 뒤에 사진을 더 붙인 형식) 업로드 테스트
# 1. 아이폰·갤럭시 인물 모드 사진 등이 MPO → 헤더는 JPEG, Pillow 형식 이름은 "MPO"
# 2. 예전에는 "파일 헤더와 실제 이미지 형식이 일치하지 않습니다" 400 으로 거부됨 → JPEG 로 받아야 함
import io

import numpy as np
from PIL import Image

from app.pipeline import ela_dq
from app.pipeline.stage0_preprocess import preprocess_bytes


def _mpo_bytes() -> bytes:
    rng = np.random.default_rng(0)
    first = Image.fromarray(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    second = Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    buf = io.BytesIO()
    first.save(buf, format="MPO", save_all=True, append_images=[second], quality=90)
    raw = buf.getvalue()
    assert Image.open(io.BytesIO(raw)).format == "MPO"
    return raw


def test_preprocess_accepts_mpo():
    pre = preprocess_bytes(_mpo_bytes())
    assert pre.mime == "image/jpeg"
    assert (pre.width, pre.height) == (320, 240)  # 첫 장


def test_dq_reads_mpo_first_frame():
    assert ela_dq._decode_y(_mpo_bytes()) is not None


def test_api_accepts_mpo(client, auth):
    r = client.post("/api/v1/analyze/image", headers=auth, files={"file": ("portrait.jpg", _mpo_bytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
