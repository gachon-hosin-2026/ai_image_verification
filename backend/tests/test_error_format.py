# 오류 응답 형식 테스트 (팀 가이드 3.4 {"error_code", "message"}, 이슈 #23)
# 1. 표의 error_code 마다 실제로 그 상황을 만들어 상태·error_code·한국어 message 를 확인
# 2. 외부 네트워크·현재 시각·.env 에 기대지 않음
#    → URL 은 DNS(getaddrinfo)와 httpx 를 monkeypatch 한 가짜 서버로, 용량 한도는 테스트 안에서 직접 정함
#    → monkeypatch 는 테스트가 끝나면 자동으로 원래대로 돌아옴
# 3. 성공 응답(AnalysisResponse·HealthResponse) 형식이 그대로인지도 확인
import asyncio
import io
import ipaddress
import json
import logging
import re
import socket
import types

import httpx
import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.api.v1 import analyze
from app.core import security
from app.core.config import RESULTS_DIR, get_settings
from app.core.errors import (
    ERROR_STATUS,
    INTERNAL_ERROR_MESSAGE,
    AppError,
    ErrorCode,
    http_exception_response,
)
from app.core.security import RateLimiter, SecurityError, read_upload_limited
from app.pipeline import stage0_preprocess as stage0
from app.pipeline.orchestrator import LoadedModels, PipelineUnavailableError
from app.schemas.analysis import AnalysisResponse, HealthResponse

IMAGE_API = "/api/v1/analyze/image"
URL_API = "/api/v1/analyze/url"
PUBLIC_IP = "93.184.216.34"  # 가짜 DNS 가 돌려줄 공인 IP (실제로 접속하지 않음)
_HANGUL = re.compile(r"[가-힣]")


# 오류 응답 공통 검사
# 1. 상태·error_code 가 기대값, message 는 비지 않은 한국어
# 2. 예전 형식 키 detail 은 없어야 함 / 422 가 아니면 errors 키도 없어야 함
def assert_error(r, status: int, code: ErrorCode) -> dict:
    assert r.status_code == status, r.text
    body = r.json()
    assert body["error_code"] == code.value, body
    assert isinstance(body["message"], str) and _HANGUL.search(body["message"]), body
    assert "detail" not in body
    if code is not ErrorCode.VALIDATION_ERROR:
        assert set(body) == {"error_code", "message"}, body
    return body


# 이미지 업로드 요청 보내기
# 1. 분석 API 에 multipart 로 파일 하나를 보냄 → 응답을 그대로 돌려줌
def _upload(client, auth, data: bytes, name: str = "a.jpg", mime: str = "image/jpeg"):
    return client.post(IMAGE_API, headers=auth, files={"file": (name, data, mime)})


# 테스트용 단색 JPEG 만들기
# 1. 메모리에서 바로 만듦 → 파일·네트워크 없이 크기·색만 바꿔 서로 다른 이미지를 얻음
def _jpeg(size=(64, 48), color=(10, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


# 업로드 용량 한도를 테스트 안에서 1MB 로 낮춤 (.env 의 MAX_UPLOAD_MB 와 상관없게)
# 1. main.settings 와 get_settings() 는 같은 객체 → 미들웨어·read_upload_limited·URL 가져오기 모두 1MB 기준
@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setattr(get_settings(), "MAX_UPLOAD_MB", 1)
    return 1024 * 1024


# ── 가짜 URL 서버 ────────────────────────────────────────────
# 외부 접속 없이 URL 분석을 테스트하는 장치
# 1. DNS: 글자 그대로의 IP 는 그 IP, 도메인은 PUBLIC_IP 로 답함 (gaierror 테스트는 따로 덮어씀)
# 2. httpx: stage0 의 httpx 이름을 가짜로 바꿔 Client 에 MockTransport 를 붙임 → handler 가 응답을 정함
#    → 전역 httpx.Client 는 건드리지 않음 (TestClient 도 httpx 를 쓰기 때문)
def _fake_getaddrinfo(host, port, *args, **kwargs):
    try:
        ip = str(ipaddress.ip_address(host))
    except ValueError:
        ip = PUBLIC_IP
    return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))]


# 가짜 인터넷 (DNS 는 공인 IP 로 답하고, 응답은 handler 가 만듦)
@pytest.fixture
def fake_web(monkeypatch):
    monkeypatch.setattr(security.socket, "getaddrinfo", _fake_getaddrinfo)

    def install(handler):
        def client_factory(**kwargs):
            return httpx.Client(transport=httpx.MockTransport(handler), **kwargs)

        fake = types.SimpleNamespace(
            Client=client_factory, TimeoutException=httpx.TimeoutException, HTTPError=httpx.HTTPError
        )
        monkeypatch.setattr(stage0, "httpx", fake)

    return install


# URL 분석 요청 보내기
# 1. 기본 주소는 가짜 서버(fake_web)가 응답하는 도메인 → 실제로 접속하지 않음
def _post_url(client, auth, url="http://news.example.com/article"):
    return client.post(URL_API, headers=auth, json={"url": url})


# ── 오류 코드 표 자체 ────────────────────────────────────────
# 1. 모든 ErrorCode 에 상태가 있음 / 가이드 표의 상태값 그대로
# 2. code 를 빠뜨린 SecurityError·AppError 는 그 자리에서 TypeError (조용히 넘어가지 않음)
def test_error_status_table():
    assert set(ERROR_STATUS) == set(ErrorCode)
    guide = {
        "INVALID_FILE_TYPE": 400, "UNSAFE_URL": 400, "IMAGE_EXTRACT_FAILED": 400, "UNAUTHORIZED": 401,
        "ANALYSIS_NOT_FOUND": 404, "ORIGINAL_GONE": 410, "FILE_TOO_LARGE": 413, "VALIDATION_ERROR": 422,
        "RATE_LIMITED": 429, "NOT_IMPLEMENTED": 501, "MODEL_NOT_READY": 503, "INTERNAL_ERROR": 500,
    }
    for name, status in guide.items():
        assert ERROR_STATUS[ErrorCode(name)] == status


# 오류 코드 없이 오류를 만들 수 없음
def test_code_is_required():
    with pytest.raises(TypeError):
        SecurityError("문구")
    with pytest.raises(TypeError):
        AppError("문구")
    e = SecurityError("문구", code=ErrorCode.FILE_TOO_LARGE)
    assert isinstance(e, ValueError) and e.status_code == 413  # 예전 except ValueError 도 그대로 잡힘


# ── 400 INVALID_FILE_TYPE ────────────────────────────────────
def test_fake_image(client, auth):
    assert_error(_upload(client, auth, b"not an image"), 400, ErrorCode.INVALID_FILE_TYPE)


# 빈 파일 → 400 INVALID_FILE_TYPE
def test_empty_file(client, auth):
    body = assert_error(_upload(client, auth, b""), 400, ErrorCode.INVALID_FILE_TYPE)
    assert body["message"] == "빈 파일입니다."


# 잘린 이미지 → 400 INVALID_FILE_TYPE
def test_corrupted_image(client, auth):
    truncated = _jpeg((200, 150))[:300]  # 헤더는 JPEG, 내용은 잘림
    body = assert_error(_upload(client, auth, truncated), 400, ErrorCode.INVALID_FILE_TYPE)
    assert body["message"] == "이미지 파일이 손상되었거나 읽을 수 없습니다."


# 해상도 초과
# 1. Pillow 는 MAX_IMAGE_PIXELS 의 2배를 넘어야 DecompressionBombError, 그 사이는 경고만 → 한도를 낮추고 2배를 확실히 넘는 이미지 사용
def test_too_many_pixels(client, auth, monkeypatch):
    limit = 1000
    size = (64, 48)
    assert size[0] * size[1] > 2 * limit
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", limit)
    body = assert_error(_upload(client, auth, _jpeg(size)), 400, ErrorCode.INVALID_FILE_TYPE)
    assert body["message"] == "이미지 해상도가 너무 큽니다."


# 해상도가 한도의 1~2배 → Pillow 는 경고만 내지만 서버가 직접 막음 (이슈 #116)
def test_pixels_between_limit_and_double(client, auth, monkeypatch):
    limit = 2000
    size = (64, 48)
    assert limit < size[0] * size[1] <= 2 * limit
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", limit)
    body = assert_error(_upload(client, auth, _jpeg(size)), 400, ErrorCode.INVALID_FILE_TYPE)
    assert body["message"] == "이미지 해상도가 너무 큽니다."


# URL 내용이 이미지가 아님 → 400 INVALID_FILE_TYPE
def test_url_content_not_image(client, auth, fake_web):
    fake_web(lambda req: httpx.Response(200, headers={"content-type": "text/plain"}, content=b"hello"))
    assert_error(_post_url(client, auth), 400, ErrorCode.INVALID_FILE_TYPE)


# ── 400 UNSAFE_URL ───────────────────────────────────────────
# 1. 포트·인증 정보는 DNS 조회 전에 걸러짐
# 2. 리터럴 IP 는 getaddrinfo 를 거친 뒤 내부 IP 검사에서 걸러짐 → 숫자 IP 라 getaddrinfo 가 그대로 돌려줘서 네트워크를 쓰지 않음
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/a.jpg",
        "http://10.0.0.1/a.jpg",
        "http://169.254.169.254/latest",
        "http://example.com:8080/a.jpg",
        "http://user:pw@example.com/a.jpg",
    ],
)
def test_unsafe_url(client, auth, url):
    assert_error(_post_url(client, auth, url), 400, ErrorCode.UNSAFE_URL)


# 공인 주소가 내부 IP 로 리다이렉트 → 리다이렉트마다 다시 검사해서 UNSAFE_URL
def test_redirect_to_private_ip(client, auth, fake_web):
    fake_web(lambda req: httpx.Response(302, headers={"location": "http://127.0.0.1/secret"}))
    assert_error(_post_url(client, auth), 400, ErrorCode.UNSAFE_URL)


# ── 400 IMAGE_EXTRACT_FAILED ─────────────────────────────────
# 가짜 서버가 httpx 예외를 내게 하는 handler 만들기
# 1. 시간 초과·연결 실패처럼 응답 대신 예외가 나는 상황을 흉내 냄 → stage0 의 except 분기를 거침
def _raise(exc_type):
    def handler(req):
        raise exc_type("가짜 네트워크 오류", request=req)

    return handler


# URL 에서 이미지를 못 받음 → 400 IMAGE_EXTRACT_FAILED + 원인별 문구
@pytest.mark.parametrize(
    "handler,message",
    [
        (lambda req: httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html><p>no image</p></html>"),
         "페이지에서 분석할 이미지를 찾지 못했습니다."),
        (lambda req: httpx.Response(404), "URL에서 콘텐츠를 가져오지 못했습니다. (HTTP 404)"),
        (lambda req: httpx.Response(403), "이 사이트는 외부에서 사진을 가져가는 것을 막고 있습니다. 사진을 저장한 뒤 파일로 올려 주세요."),
        (lambda req: httpx.Response(302, headers={"location": str(req.url)}), "리다이렉트 횟수가 너무 많습니다."),
        (_raise(httpx.ReadTimeout), "URL 응답 시간이 초과되었습니다."),
        (_raise(httpx.ConnectError), "URL에 연결하지 못했습니다."),
    ],
    ids=["no-image", "http-404", "http-403-blocked", "redirect-loop", "timeout", "connect-error"],
)
def test_image_extract_failed(client, auth, fake_web, handler, message):
    fake_web(handler)
    body = assert_error(_post_url(client, auth), 400, ErrorCode.IMAGE_EXTRACT_FAILED)
    assert body["message"] == message


# 아주 천천히 보내는 서버 → 전체 시간 한도(timeout × URL_TOTAL_TIMEOUT_FACTOR)를 넘으면 받는 도중에 중단 (이슈 #116)
# 1. 시계를 가짜로 바꿈: 시작 0초 → 리다이렉트 확인 1초 → 첫 조각을 받은 뒤 1000초
def test_url_total_deadline(client, auth, fake_web, monkeypatch):
    fake_web(lambda req: httpx.Response(200, headers={"content-type": "image/jpeg"}, content=b"x" * 10))
    clock = iter([0.0, 1.0, 1000.0])
    monkeypatch.setattr(stage0, "time", types.SimpleNamespace(monotonic=lambda: next(clock, 1000.0)))
    body = assert_error(_post_url(client, auth), 400, ErrorCode.IMAGE_EXTRACT_FAILED)
    assert body["message"] == "URL 응답 시간이 초과되었습니다."


# 없는 도메인 → 400 IMAGE_EXTRACT_FAILED
def test_domain_not_found(client, auth, fake_web, monkeypatch):
    fake_web(lambda req: httpx.Response(200))

    def no_dns(*args, **kwargs):
        raise socket.gaierror("가짜 DNS 실패")

    monkeypatch.setattr(security.socket, "getaddrinfo", no_dns)
    body = assert_error(_post_url(client, auth), 400, ErrorCode.IMAGE_EXTRACT_FAILED)
    assert body["message"] == "URL의 도메인을 찾을 수 없습니다."


# 가짜 서버가 제대로 동작하는지 확인용 성공 경로 (HTML → og:image → 이미지)
def test_fake_web_success(client, auth, fake_web):
    img = _jpeg()

    def handler(req):
        if req.url.path == "/article":
            return httpx.Response(200, headers={"content-type": "text/html"},
                                  content=b'<meta property="og:image" content="/img.jpg">')
        return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=img)

    fake_web(handler)
    r = _post_url(client, auth)
    assert r.status_code == 200, r.text
    assert set(r.json()) == set(AnalysisResponse.model_fields)


# 형식을 바꿔 주는 사진 서버 (이슈 #114)
# 1. 사진 요청의 Accept에 image/avif가 있으면 AVIF, 없으면 WEBP, JPEG를 줌
# 2. 누가 Accept에 image/avif를 다시 넣으면 400 INVALID_FILE_TYPE이 나서 테스트가 실패함
def test_url_server_switches_to_avif(client, auth, fake_web):
    webp = io.BytesIO()
    Image.new("RGB", (64, 48), (10, 120, 200)).save(webp, format="WEBP")
    accepts = []

    def handler(req):
        if req.url.path == "/article":
            return httpx.Response(200, headers={"content-type": "text/html"},
                                  content=b'<meta property="og:image" content="/photo.jpg">')
        accepts.append(req.headers.get("accept", ""))
        if "image/avif" in accepts[-1]:
            return httpx.Response(200, headers={"content-type": "image/avif"},
                                  content=b"\x00\x00\x00\x1cftypavif" + b"\x00" * 64)
        if "image/webp" in accepts[-1]:
            return httpx.Response(200, headers={"content-type": "image/webp"}, content=webp.getvalue())
        return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=_jpeg())

    fake_web(handler)
    r = _post_url(client, auth)
    assert r.status_code == 200, r.text
    assert accepts and "image/avif" not in accepts[0]


# ── 413 FILE_TOO_LARGE ───────────────────────────────────────
# 1. 미들웨어: Content-Length 가 한도+1MB 를 넘으면 라우팅 전에 413 → 없는 주소로 보내도 413 (404·401 보다 먼저)
def test_too_large_middleware(client, small_limit):
    r = client.post("/api/v1/no-such-path", content=b"x" * (small_limit * 2 + 10))
    assert_error(r, 413, ErrorCode.FILE_TOO_LARGE)


# 2. read_upload_limited: 미들웨어 여유분(1MB) 안쪽이지만 한도는 넘는 업로드
#    → 요청 크기가 미들웨어 기준(한도+1MB) 이하인지 확인 → 여유분이 바뀌어 미들웨어가 대신 막으면 이 테스트가 실패해서 알려줌
def test_too_large_upload(client, auth, small_limit):
    r = _upload(client, auth, b"\xff\xd8\xff" + b"0" * (small_limit + 1000))
    assert int(r.request.headers["content-length"]) <= small_limit + 1024 * 1024  # 미들웨어는 통과하는 크기
    body = assert_error(r, 413, ErrorCode.FILE_TOO_LARGE)
    assert body["message"] == "파일 크기가 너무 큽니다. 최대 1MB까지 업로드할 수 있습니다."


# 3. Content-Length 없이 들어오는 경우를 함수로 직접 확인
def test_read_upload_limited_direct():
    file = UploadFile(io.BytesIO(b"x" * 11), filename="a.jpg")
    with pytest.raises(SecurityError) as e:
        asyncio.run(read_upload_limited(file, max_bytes=10))
    assert e.value.code is ErrorCode.FILE_TOO_LARGE and e.value.status_code == 413


# 4. URL 응답이 한도 초과 (받는 도중 / 이미지 직링크가 한도 초과 / HTML 의 대표 이미지가 한도 초과)
@pytest.mark.parametrize("case", ["stream-over-html-limit", "direct-image", "og-image"])
def test_too_large_url(client, auth, fake_web, small_limit, case):
    big = b"\xff\xd8\xff" + b"0" * (small_limit + 1000)  # 1MB 초과 (HTML 한도 5MB 보다는 작음)
    huge = b"0" * (stage0.MAX_HTML_BYTES + 10)

    def handler(req):
        if case == "stream-over-html-limit":
            return httpx.Response(200, headers={"content-type": "text/html"}, content=huge)
        if case == "direct-image":
            return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=big)
        if req.url.path == "/article":
            return httpx.Response(200, headers={"content-type": "text/html"},
                                  content=b'<meta property="og:image" content="/big.jpg">')
        return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=big)

    fake_web(handler)
    assert_error(_post_url(client, auth), 413, ErrorCode.FILE_TOO_LARGE)


# ── 401 UNAUTHORIZED ─────────────────────────────────────────
@pytest.mark.parametrize("headers", [{}, {"X-Access-Key": "wrong"}], ids=["no-key", "wrong-key"])
def test_unauthorized(client, jpeg_bytes, headers):
    r = client.post(IMAGE_API, headers=headers, files={"file": ("a.jpg", jpeg_bytes, "image/jpeg")})
    assert_error(r, 401, ErrorCode.UNAUTHORIZED)


# 키 없이 API 문서 → 401 UNAUTHORIZED
def test_openapi_unauthorized(client):
    assert_error(client.get("/openapi.json"), 401, ErrorCode.UNAUTHORIZED)


# ── 404 ANALYSIS_NOT_FOUND / 410 ORIGINAL_GONE ───────────────
def test_analysis_not_found(client, auth):
    r = client.post("/api/v1/feedback", headers=auth, json={"analysis_id": "nope", "user_label": "AI"})
    assert_error(r, 404, ErrorCode.ANALYSIS_NOT_FOUND)
    r = client.post("/api/v1/analyze/recompress-test", headers=auth, json={"analysis_id": "nope"})
    assert_error(r, 404, ErrorCode.ANALYSIS_NOT_FOUND)


# 원본 파일이 지워진 분석으로 재압축 테스트 → 410 ORIGINAL_GONE
def test_original_gone(client, auth):
    aid = _upload(client, auth, _jpeg(color=(1, 2, 3))).json()["analysis_id"]
    originals = list(RESULTS_DIR.glob(f"{aid}_orig.*"))
    assert len(originals) == 1
    originals[0].unlink()
    r = client.post("/api/v1/analyze/recompress-test", headers=auth, json={"analysis_id": aid})
    assert_error(r, 410, ErrorCode.ORIGINAL_GONE)


# ── 422 VALIDATION_ERROR ─────────────────────────────────────
# 1. 기존 문구 그대로 + errors(필드별 상세) 리스트
def test_validation_error(client, auth):
    r = client.post("/api/v1/feedback", headers=auth, json={"user_label": "NOT_A_LABEL"})
    body = assert_error(r, 422, ErrorCode.VALIDATION_ERROR)
    assert body["message"] == "요청 형식이 올바르지 않습니다. 필드 이름과 값을 확인하세요."
    assert isinstance(body["errors"], list) and body["errors"]
    assert set(body) == {"error_code", "message", "errors"}


# ── 429 RATE_LIMITED ─────────────────────────────────────────
# 1. 1분 1회 제한기로 바꿔 두 번 연속 요청 → 두 번째 429 (60초 안이므로 시각에 상관없이 막힘)
def test_rate_limited(client, auth, monkeypatch):
    monkeypatch.setattr(main, "rate_limiter", RateLimiter(per_minute=1))
    client.post("/api/v1/feedback", headers=auth, json={})
    r = client.post("/api/v1/feedback", headers=auth, json={})
    assert_error(r, 429, ErrorCode.RATE_LIMITED)
    assert 1 <= int(r.headers["Retry-After"]) <= 61


# ── 501 / 503 / 500 ──────────────────────────────────────────
# 분석 파이프라인이 지정한 예외를 내게 바꿈
# 1. analyze 모듈의 run_pipeline 을 monkeypatch → 501·503·500 변환만 따로 확인 (테스트가 끝나면 원래대로)
def _pipeline_raises(monkeypatch, exc):
    def boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(analyze, "run_pipeline", boom)


# 아직 구현 안 된 단계 → 501 NOT_IMPLEMENTED + Mock 모드 안내
def test_not_implemented(client, auth, monkeypatch):
    _pipeline_raises(monkeypatch, NotImplementedError("Stage 5 조작 범위 판정이 아직 구현되지 않았습니다."))
    body = assert_error(_upload(client, auth, _jpeg()), 501, ErrorCode.NOT_IMPLEMENTED)
    assert body["message"].endswith("(개발 중에는 USE_MOCK_PIPELINE=true 로 실행하세요)")


# 모델이 없음 → 503 MODEL_NOT_READY
def test_model_not_ready(client, auth, monkeypatch):
    _pipeline_raises(monkeypatch, PipelineUnavailableError("AI 모델이 로드되지 않았습니다. models/ 폴더의 가중치 파일을 확인하세요."))
    assert_error(_upload(client, auth, _jpeg()), 503, ErrorCode.MODEL_NOT_READY)


# 500: 응답에는 고정 문구만, 예외 내용은 로그에만 / CORS·보안 헤더가 붙음(catch_unhandled 미들웨어가 처리했다는 뜻)
# 1. 스스로 준비: app_models(conftest) 로 app.state.models 를 직접 넣고 끝나면 되돌림 → 세션 client 에 기대지 않음
# 2. DB 는 쓰지 않음: conftest 의 CACHE_MATCH=off 라 캐시 조회를 건너뛰고, run_pipeline 에서 바로 예외 → 저장 전 종료
# 3. raw_client 는 with 없이 씀 → lifespan 을 다시 돌리지 않음 (with 로 열면 닫힐 때 app.state.models=None 이 되어 다른 테스트가 깨짐)
def test_internal_error_hides_details(auth, app_models, monkeypatch, caplog):
    app_models(LoadedModels())
    _pipeline_raises(monkeypatch, RuntimeError("secret-xyz C:\\internal\\path"))
    raw_client = TestClient(main.app, raise_server_exceptions=False)
    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        r = raw_client.post(IMAGE_API, headers={**auth, "Origin": "http://front.example"},
                            files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
    body = assert_error(r, 500, ErrorCode.INTERNAL_ERROR)
    assert body["message"] == INTERNAL_ERROR_MESSAGE
    assert "secret-xyz" not in r.text and "Traceback" not in r.text and "internal" not in r.text
    assert "secret-xyz" in caplog.text
    assert r.headers.get("access-control-allow-origin") == "*"
    assert r.headers.get("x-frame-options") == "DENY"


# 바깥 미들웨어(횟수 제한)에서 난 예외 → 보조 Exception 핸들러가 500 INTERNAL_ERROR
# 1. catch_unhandled 보다 바깥이라 Starlette 가 가장 바깥에서 처리 → 형식·고정 문구·로그만 확인
#    (이 경로는 CORS·보안 헤더가 붙지 않는 것이 알려진 한계라 헤더는 확인하지 않음, main.py 주석 참고)
# 2. 제한기를 예외 내는 가짜로 바꿈 → 테스트가 끝나면 monkeypatch 가 원래대로 돌림
def test_internal_error_outside_catch_unhandled(auth, monkeypatch, caplog):
    class BrokenLimiter:
        def check(self, key):
            raise RuntimeError("secret-limiter C:/internal/path")

    monkeypatch.setattr(main, "rate_limiter", BrokenLimiter())
    raw_client = TestClient(main.app, raise_server_exceptions=False)
    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        r = raw_client.post("/api/v1/feedback", headers=auth, json={})
    body = assert_error(r, 500, ErrorCode.INTERNAL_ERROR)
    assert body["message"] == INTERNAL_ERROR_MESSAGE
    assert "secret-limiter" not in r.text and "internal" not in r.text
    assert "secret-limiter" in caplog.text


# ── Starlette 기본 오류 (가이드 표 추가분) ───────────────────
def test_unknown_path(client):
    assert_error(client.get("/no-such-path"), 404, ErrorCode.NOT_FOUND)


# 없는 결과 이미지 → 404 NOT_FOUND
def test_static_missing_file(client):
    assert_error(client.get("/static/results/no-such-file.png"), 404, ErrorCode.NOT_FOUND)


# 허용 안 된 HTTP 메서드 → 405 + Allow 헤더
def test_method_not_allowed(client, auth):
    r = client.get("/api/v1/feedback", headers=auth)
    assert_error(r, 405, ErrorCode.METHOD_NOT_ALLOWED)
    assert "POST" in r.headers["allow"]


# 깨진 multipart 본문 (헤더 줄에 ':' 없음) → FastAPI 의 HTTPException(400, "There was an error parsing the body")
# 1. 영어 문구가 한국어 고정 문구로 바뀌어 나가는지 확인
def test_broken_multipart(client, auth):
    r = client.post(
        IMAGE_API,
        headers={**auth, "content-type": "multipart/form-data; boundary=xyz"},
        content=b"--xyz\r\nbadheader\r\n\r\ndata\r\n--xyz--\r\n",
    )
    body = assert_error(r, 400, ErrorCode.BAD_REQUEST)
    assert body["message"] == "요청을 처리할 수 없습니다. 보낸 내용을 확인하세요."


# HTTPException 문구 판별: 한글이 있으면 그대로, 없으면(영어 기본 문구 등) 코드별 한국어 고정 문구
# 1. 표에 없는 상태는 원래 상태 그대로 (4xx → BAD_REQUEST, 5xx → INTERNAL_ERROR)
@pytest.mark.parametrize(
    "status,detail,code,keeps_detail",
    [
        (404, "Not Found", ErrorCode.NOT_FOUND, False),
        (404, "찾는 항목이 없습니다.", ErrorCode.NOT_FOUND, True),
        (409, "이미 처리된 요청입니다.", ErrorCode.BAD_REQUEST, True),
        (409, "Conflict", ErrorCode.BAD_REQUEST, False),
        (502, "Bad Gateway", ErrorCode.INTERNAL_ERROR, False),
        (400, {"some": "dict"}, ErrorCode.BAD_REQUEST, False),
    ],
)
def test_http_exception_message(status, detail, code, keeps_detail):
    r = http_exception_response(status, detail, {"X-Test": "1"})
    body = json.loads(r.body)
    assert r.status_code == status and r.headers["x-test"] == "1"
    assert body["error_code"] == code.value
    assert _HANGUL.search(body["message"])
    assert (body["message"] == detail) is keeps_detail


# ── 성공 응답 형식 그대로 ────────────────────────────────────
def test_success_shapes_unchanged(client, auth):
    r = _upload(client, auth, _jpeg(color=(9, 9, 9)))
    assert r.status_code == 200
    assert set(r.json()) == set(AnalysisResponse.model_fields)
    h = client.get("/health")
    assert h.status_code == 200
    assert set(h.json()) == set(HealthResponse.model_fields)
