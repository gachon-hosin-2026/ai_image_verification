# 테스트 공통 준비 코드
# 1. 앱을 불러오기 전에 테스트용 환경 변수를 먼저 설정함. 그래서 내 .env 나 실제 DB 를 건드리지 않음
# 2. client: 서버를 실제로 띄우지 않고 요청을 보내볼 수 있는 테스트 클라이언트 (lifespan 포함)
# 3. 이미지 픽스처: 테스트용 JPEG / PNG / 가짜 파일을 메모리에서 만듦
import io
import os
import tempfile

import numpy as np
import pytest
from PIL import Image

TEST_KEY = "test-access-key"
_tmp = tempfile.mkdtemp()
os.environ.update(
    {
        "USE_MOCK_PIPELINE": "true",
        "MOCK_SCORE_MODE": "fixed",
        "MOCK_STAGE3": "false",  # 내 .env 설정·models/detector.onnx 유무와 상관없이 같은 결과가 나오게 (딥러닝 켬은 test_mock_stage3 에서 따로)
        "ACCESS_KEY": TEST_KEY,
        "RATE_LIMIT_PER_MIN": "1000",  # 일반 테스트는 제한에 안 걸리게 (제한 자체는 따로 테스트)
        "DATABASE_URL": f"sqlite:///{_tmp}/test.db",
        "CACHE_MATCH": "off",
        "ALLOW_ORIGINS": "*",
        "TRAIN_EXPORT_DIR": "",  # 내 .env 에 드라이브 폴더가 있어도 테스트가 그리로 복사하지 않게 (복사 테스트는 tmp_path 로 따로)
    }
)

from fastapi.testclient import TestClient  # noqa: E402

import app.main as main_module  # noqa: E402

app = main_module.app
# 예시의 편집 흔적 그림을 뒤에서 만드는 작업은 끔 → Stage 2 함수를 바꿔 끼우는 테스트와 겹치지 않게 (직접 부르는 테스트는 test_showcase)
main_module.make_ela_images = lambda: None


# 테스트용 API 클라이언트 (서버 시작·종료 과정까지 실행)
@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


# 접근 키 헤더
@pytest.fixture
def auth():
    return {"X-Access-Key": TEST_KEY}


# 무작위 무늬 이미지를 지정한 형식으로 저장한 바이트
def _image_bytes(fmt: str) -> bytes:
    rng = np.random.default_rng(0)
    arr = (rng.random((120, 160, 3)) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


# 테스트용 JPEG
@pytest.fixture
def jpeg_bytes():
    return _image_bytes("JPEG")


# 테스트용 PNG
@pytest.fixture
def png_bytes():
    return _image_bytes("PNG")


# 테스트 동안만 app.state.models 를 바꿔 넣는 장치 (끝나면 원래 값으로 되돌림)
# 1. app_models(LoadedModels(...)) 처럼 넣을 값을 넘김 → 테스트가 끝나면 원래 값 복원, 원래 없었으면 지움
#    → 세션 client 의 lifespan 이 먼저 돌았는지와 상관없이 같은 상태에서 시작하고, 다음 테스트에 영향을 남기지 않음
# 2. monkeypatch.setattr 을 쓰지 않는 이유: pytest 9.2.0 에서는 monkeypatch 가 되돌릴 때 State 의 값을 지움 (9.1.1 이하는 정상 복원)
#    → Starlette State 는 값을 __dict__ 가 아닌 _state 에 저장해서 생기는 문제 → 뒤에 오는 API 테스트가 models 없이 실패했음
@pytest.fixture
def app_models():
    state = app.state
    had = hasattr(state, "models")
    old = getattr(state, "models", None)

    def install(models):
        state.models = models
        return models

    yield install
    if had:
        state.models = old
    elif hasattr(state, "models"):
        del state.models
