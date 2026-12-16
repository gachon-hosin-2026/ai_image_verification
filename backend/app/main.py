# 서버 시작점 코드 (uvicorn app.main:app 으로 실행)
# 1. 서버가 켜질 때 폴더·DB·모델을 한 번만 준비함(lifespan). 그래서 요청마다 모델을 다시 불러오지 않음
# 2. CORS 설정으로 다른 주소(Vercel 프론트엔드)에서 API 호출 허용
# 3. /static/results 를 열어서 프론트엔드가 결과 이미지를 바로 표시할 수 있게 함
# 4. 보안: 분석 API 는 접근 키 필요, IP 별 요청 횟수 제한, 보안 헤더, 키가 있을 때만 /docs 공개
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import Depends, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.v1.analyze import router as analyze_router
from app.api.v1.showcase import router as showcase_router
from app.core.concurrency import AnalysisSlots
from app.core.config import MODELS_DIR, RESULTS_DIR, Settings, get_settings
from app.core.errors import (
    INTERNAL_ERROR_MESSAGE,
    VALIDATION_ERROR_MESSAGE,
    AppError,
    ErrorCode,
    error_response,
    http_exception_response,
)
from app.core.security import (
    ACCESS_KEY_HEADER,
    RateLimiter,
    client_ip,
    key_matches,
    require_access_key,
    too_large_message,
)
from app.core.showcase_examples import make_ela_images, register_examples
from app.db.database import init_db
from app.pipeline import stage3_model, stage4_ensemble
from app.pipeline.orchestrator import LoadedModels, ensure_sample_artifacts, stage_ready
from app.schemas.analysis import ErrorResponse, HealthResponse

logger = logging.getLogger("uvicorn.error")
settings = get_settings()
rate_limiter = RateLimiter(settings.RATE_LIMIT_PER_MIN)


# 메타 분류기 불러오기 (SCORE_MODE=meta 일 때, 서버 시작 때 한 번)
# 1. 파일이 없거나 형식이 다르면 경고 로그만 남기고 None → lifespan 이 dl 방식으로 바꿔 분석은 계속 됨
#    → 분류기 파일은 Git 에 없어서(공개 저장소) 받지 못한 PC 에서도 서버가 503 없이 동작
# 2. 구간 제한(gate)이 없는 예전 분류기(meta_exp013 등)도 None → dl 방식
#    → 예전 .env 의 META_CLASSIFIER_FILE=meta_xgb.joblib 이 남아 있어도 검증 안 된 방식으로 모든 사진을 계산하지 않게
# 3. 분류기 파일의 딥러닝 모델 지문이 지금 detector.onnx 와 다르거나 지문이 없으면 None → dl 방식
#    → 딥러닝 모델만 바꾸고(예: exp013 → exp023) 분류기를 다시 학습하지 않았을 때 엉뚱한 점수를 막음
def _load_meta_or_none(path: Path, session: Any = None) -> Any:
    try:
        clf = stage4_ensemble.load_meta_classifier(path)
    except (FileNotFoundError, OSError, ValueError) as e:
        logger.warning("메타 분류기를 못 불러와 dl 점수 방식으로 시작합니다: %s", e)
        return None
    if clf.gate is None:
        logger.warning("구간 제한 없는 예전 메타 분류기(%s)라 dl 점수 방식으로 시작합니다. "
                       "지금 detector.onnx 로 메타 분류기를 다시 학습하세요 (10_meta_experiment.py --save)", clf.info.get("name", path.name))
        return None
    if session is not None:
        name = clf.info.get("name", path.name)
        if clf.detector is None:
            logger.warning("메타 분류기(%s)에 딥러닝 모델 지문이 없어 dl 점수 방식으로 시작합니다", name)
            return None
        if not stage3_model.same_fingerprint(clf.detector, stage3_model.fingerprint(session)):
            logger.warning("메타 분류기(%s)가 학습 때와 다른 딥러닝 모델(detector.onnx)이라 dl 점수 방식으로 시작합니다. "
                           "지금 모델로 메타 분류기를 다시 학습하세요", name)
            return None
    return clf


# Mock 모드에서 딥러닝 모델(Stage 3) 불러오기 → 세션 또는 None
# 1. USE_MOCK_PIPELINE=true 이고 MOCK_STAGE3=true 일 때만 models_dir/ONNX_MODEL_FILE 을 불러옴 → 기본(꺼짐)이면 None
#    (Git 에는 모델 파일이 없어서 기본은 꺼 둠, config.py MOCK_STAGE3 설명)
# 2. 파일 없음·형식 오류 등 어떤 실패든 경고 로그만 남기고 None → 서버는 정상으로 켜지고 Mock 그대로 동작
# 3. 메타 분류기(Stage 4)는 Mock 에서 불러오지 않음 / Production 모델 로드는 lifespan 의 다른 갈래에서 그대로
def _load_mock_stage3(cfg: Settings, models_dir: Path) -> Any:
    if not (cfg.USE_MOCK_PIPELINE and cfg.MOCK_STAGE3):
        return None
    path = models_dir / cfg.ONNX_MODEL_FILE
    try:
        session = stage3_model.load_model(path)
    except Exception as e:  # 파일 없음(FileNotFoundError)·형식 오류(ValueError)·onnxruntime 오류 모두
        logger.warning("Mock 딥러닝 모델 로드 실패 → 딥러닝은 '기능 구현 안됨' 으로 계속: %s", e)
        return None
    logger.info("Mock 모드에서 딥러닝 모델 사용: %s (점수는 계속 Mock)", path.name)
    return session


# 서버 시작·종료 때 할 일
# 1. 결과 폴더·DB 준비 → 실제 모드면 모델 불러오기 → 동시 분석 자리 만들기
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 서버 시작 시 1번 실행
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    ensure_sample_artifacts()
    register_examples()  # 첫 화면 기본 예시 (core/showcase_examples.py)

    if settings.auth_enabled:
        logger.info("접근 키 사용 중 — 분석 API 와 /docs 는 키가 있어야 열립니다.")
    else:
        logger.warning("ACCESS_KEY 가 비어 있습니다. 외부 공개(터널) 전에 .env 에 접근 키를 넣으세요.")

    models = LoadedModels()
    if settings.USE_MOCK_PIPELINE:
        logger.info("Mock 모드로 시작합니다. (MOCK_STAGE3=%s)", settings.MOCK_STAGE3)
        models.onnx_session = _load_mock_stage3(settings, MODELS_DIR)
    else:
        # 모델은 여기서만 불러옴 (요청마다 불러오기 금지)
        # 메타 분류기는 SCORE_MODE=meta 일 때만 (dl 은 딥러닝 점수 + 메타데이터 가감점)
        models.score_mode = settings.SCORE_MODE
        try:
            models.onnx_session = stage3_model.load_model(MODELS_DIR / settings.ONNX_MODEL_FILE)
        except (NotImplementedError, FileNotFoundError, OSError, ValueError) as e:
            # 파일이 없거나(FileNotFoundError) 입력이나 출력 형식이 다르면(ValueError) 서버는 켜지고 분석 요청에는 503
            # → 파일이 깨진 경우(onnxruntime InvalidProtobuf)는 여기서 안 잡혀 서버가 켜지지 않음
            logger.warning("모델 로드 실패: %s", e)
        if models.onnx_session is not None and settings.SCORE_MODE == stage4_ensemble.SCORE_MODE_META:
            models.meta_classifier = _load_meta_or_none(MODELS_DIR / settings.META_CLASSIFIER_FILE, models.onnx_session)
            if models.meta_classifier is None:
                models.score_mode = stage4_ensemble.SCORE_MODE_DL
        if models.onnx_session is not None:
            logger.info("모델 로드 완료 (점수 방식: %s)", models.score_mode)
    # 딥러닝 모델 지문 → 캐시 서명에 넣음 (모델 파일만 바꿔도 예전 결과를 다시 쓰지 않게, orchestrator.pipeline_signature)
    if models.onnx_session is not None:
        try:
            models.detector_fp = stage3_model.fingerprint(models.onnx_session)
        except Exception:  # 지문은 캐시 구분용이라 실패해도 서버는 켜짐 (버전·단계 준비 여부로만 구분)
            logger.warning("딥러닝 모델 지문 계산 실패", exc_info=True)
        if models.meta_classifier is not None:
            clf = models.meta_classifier
            logger.info("메타 분류기: %s (구간 %s, 보정 %s)", clf.info.get("name", "?"), clf.gate, clf.calibration is not None)
    app.state.models = models
    # 동시 분석 수 제한 (core/concurrency.py)
    app.state.analysis_slots = AnalysisSlots(settings.MAX_CONCURRENT_ANALYSES, settings.MAX_QUEUED_ANALYSES)
    # 예시의 편집 흔적 그림은 몇 초 걸려서 서버를 먼저 열고 뒤에서 만듦 (처음 한 번만)
    ela_task = asyncio.create_task(asyncio.to_thread(make_ela_images))
    yield
    # 서버 종료 시 정리
    await ela_task
    app.state.models = None


# 접근 키를 쓰면 기본 /docs 를 끄고 아래 보호된 /docs 로 대체
_lock_docs = settings.auth_enabled
app = FastAPI(
    title="AI 이미지 진위 판별 API",
    description="업로드 이미지 또는 뉴스/커뮤니티 URL 이미지가 실사인지 AI 생성인지 판별합니다. "
    "점수가 높을수록 실사, 낮을수록 AI 생성 가능성이 높습니다.\n\n"
    "분석 API 를 테스트하려면 오른쪽 위 **Authorize** 에 접근 키를 넣으세요.",
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url=None if _lock_docs else "/docs",
    redoc_url=None if _lock_docs else "/redoc",
    openapi_url=None if _lock_docs else "/openapi.json",
)

# 처리되지 않은 예외 → 500 INTERNAL_ERROR (가장 안쪽 미들웨어라 가장 먼저 선언)
# 1. 예외 내용·스택은 logger.exception 으로 서버 로그에만 남김 → 응답에는 고정 문구만 (내부 정보 노출 방지)
# 2. 가장 안쪽에서 잡아서 응답으로 바꿈 → 바깥의 보안 헤더·CORS 미들웨어를 거치므로 500 에도 CORS 헤더가 붙음
#    (exception_handler(Exception) 만 쓰면 Starlette 가 CORS 바깥에서 처리해서 프론트가 메시지를 못 읽음)
# 3. AppError·HTTPException·422 는 이보다 안쪽의 예외 핸들러가 이미 응답으로 바꿔서 여기로 오지 않음
# 4. 테스트에서도 예외가 위로 올라가지 않고 500 응답이 됨 (TestClient 기본값이어도) → 테스트가 뜻밖의 500 으로 실패하면 원인은 pytest 의 captured log 에서 확인
@app.middleware("http")
async def catch_unhandled(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception:
        logger.exception("처리되지 않은 오류: %s %s", request.method, request.url.path)
        return error_response(ErrorCode.INTERNAL_ERROR, INTERNAL_ERROR_MESSAGE)


# 너무 큰 업로드를 미리 차단
# 1. 요청 헤더의 크기(Content-Length)가 20MB+여유분을 넘으면 본문을 받기 전에 413
# 2. 헤더가 없는 경우는 security.read_upload_limited 에서 한 번 더 막음
# 3. 미들웨어는 예외 핸들러 바깥이라 raise 대신 error_response 로 바로 응답 → 형식은 다른 오류와 같음
@app.middleware("http")
async def reject_oversized_upload(request: Request, call_next):
    cl = request.headers.get("content-length")
    if request.method == "POST" and cl and cl.isdigit():
        if int(cl) > settings.max_upload_bytes + 1024 * 1024:  # multipart 헤더 여유분 1MB
            return error_response(ErrorCode.FILE_TOO_LARGE, too_large_message(settings.max_upload_bytes))
    return await call_next(request)


# 같은 IP 의 분석 요청(POST /api/...) 횟수 제한
# 1. 1분에 RATE_LIMIT_PER_MIN 번을 넘으면 429 RATE_LIMITED + Retry-After(몇 초 뒤 다시) 헤더
# 2. 조회(GET)·이미지 보기는 제한하지 않음. 그래서 결과 화면 표시는 영향 없음
@app.middleware("http")
async def limit_request_rate(request: Request, call_next):
    if request.method == "POST" and request.url.path.startswith("/api/"):
        wait = rate_limiter.check(client_ip(request))
        if wait:
            return error_response(
                ErrorCode.RATE_LIMITED,
                f"요청이 너무 많습니다. {wait}초 후에 다시 시도하세요.",
                headers={"Retry-After": str(wait)},
            )
    return await call_next(request)


# 모든 응답에 기본 보안 헤더 추가
# 1. nosniff: 브라우저가 파일 형식을 멋대로 추측해 스크립트로 실행하는 것 방지
# 2. DENY: 다른 사이트가 이 서버 화면을 iframe 으로 몰래 띄우는 것(클릭재킹) 방지
# 3. no-referrer: 외부로 나갈 때 접속 주소(키 포함 가능)가 전달되지 않게 함
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


# CORS 는 가장 바깥에 둠 (마지막에 추가한 미들웨어가 가장 먼저 실행됨)
# 1. 그래서 413·429 같은 차단 응답에도 CORS 헤더가 붙어, 프론트에서 한국어 오류 메시지를 읽을 수 있음
_origins = settings.allow_origins_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials="*" not in _origins,  # "*" 일 때는 credentials 를 켤 수 없음
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Retry-After"],  # 다른 주소의 프론트도 429 응답의 "몇 초 뒤 다시" 를 읽을 수 있게
)


# 전역 오류 핸들러 — 모든 오류를 {"error_code", "message"} 로 응답 (core/errors.py)
# 1. AppError(SecurityError 포함): 코드에 정해진 상태 + 한국어 문구 그대로
# 2. HTTPException(Starlette 기본 404·405, 본문 파싱 실패 400 등): 상태는 그대로, 코드는 상태에서 정함, Allow 같은 헤더 유지
# 3. 요청 필드 오류(422): VALIDATION_ERROR + 필드별 상세 errors
# 4. 그 밖의 예외: catch_unhandled 미들웨어가 먼저 잡음. 여기 Exception 핸들러는 그 밖에서 난 예외용 보조 → 같은 고정 문구
#    → catch_unhandled 보다 바깥(용량·횟수 제한·보안 헤더·CORS 미들웨어)에서 난 예외만 여기로 옴
#    → 이 경로의 500 에는 CORS·보안 헤더가 붙지 않음 (Starlette 가 가장 바깥에서 처리) → 프론트는 message 대신 네트워크 오류로 봄
#    → Starlette 가 응답 뒤 예외를 다시 던지므로 uvicorn 로그에 같은 스택이 두 번 남을 수 있음
@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    return error_response(exc.code, exc.message, headers=exc.headers)


# FastAPI·Starlette 기본 HTTP 오류 → 우리 오류 형식({error_code, message})으로 바꿈
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return http_exception_response(exc.status_code, exc.detail, exc.headers)


# 요청 형식 오류(422) → 우리 오류 형식으로 바꿈
@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return error_response(
        ErrorCode.VALIDATION_ERROR, VALIDATION_ERROR_MESSAGE, errors=jsonable_encoder(exc.errors())
    )


# 처리 못 한 예외 → 로그만 남기고 사용자에게는 내부 정보 없이 500
@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("처리되지 않은 오류: %s %s", request.method, request.url.path, exc_info=exc)
    return error_response(ErrorCode.INTERNAL_ERROR, INTERNAL_ERROR_MESSAGE)


app.mount("/static/results", StaticFiles(directory=RESULTS_DIR), name="results")
# 분석·피드백 API 전체에 접근 키 검사 적용
# responses: Swagger 문서에 오류 응답 형식(ErrorResponse)을 보여주기 위한 것 → 실제 응답 내용에는 영향 없음
_ERROR_DOCS = {code: {"model": ErrorResponse} for code in (400, 401, 404, 410, 413, 422, 429, 500, 501, 503)}
app.include_router(analyze_router, dependencies=[Depends(require_access_key)], responses=_ERROR_DOCS)
# 첫 화면 예시는 키를 넣기 전 첫 화면에서도 보여야 해서 키 없이 엶 (api/v1/showcase.py)
app.include_router(showcase_router)


# 서버 상태 확인 (/, /health)
# 1. 상태·모드(mock/production)·버전 + 단계별 준비 여부(stages) → 프론트가 준비 안 된 단계를 "기능 구현 안됨" 으로 표시
# 2. stages 는 서버 시작 때 실제로 불러온 모델(app.state.models)로 계산 → 딥러닝은 모델이 있을 때만 True
@app.get("/", response_model=HealthResponse, tags=["health"])
@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health(request: Request) -> HealthResponse:
    models = getattr(request.app.state, "models", None)
    return HealthResponse(status="ok", mode=settings.mode, version=settings.APP_VERSION, stages=stage_ready(models))


# ── 키로 보호된 /docs (ACCESS_KEY 가 있을 때만 사용) ─────────
# 1. /docs 에 들어오면 접근 키 입력 화면을 보여줌
# 2. 키가 맞으면 Swagger 화면을 띄우고, 그 화면이 /openapi.json?key=... 로 API 목록을 받아옴
# 3. 키가 틀리면 API 목록(어떤 주소가 있는지)도 보여주지 않음
if _lock_docs:

    def _key_from(request: Request) -> str | None:
        return request.query_params.get("key") or request.headers.get(ACCESS_KEY_HEADER)

    @app.get("/openapi.json", include_in_schema=False)
    async def protected_openapi(request: Request):
        if not key_matches(_key_from(request), settings.ACCESS_KEY):
            return error_response(ErrorCode.UNAUTHORIZED, "접근 키가 필요합니다.")
        return JSONResponse(app.openapi())

    @app.get("/docs", include_in_schema=False)
    async def protected_docs(request: Request):
        key = _key_from(request)
        if key_matches(key, settings.ACCESS_KEY):
            return get_swagger_ui_html(
                openapi_url=f"/openapi.json?key={quote(key or '')}",
                title="AI 이미지 진위 판별 API — 문서",
                swagger_ui_parameters={"persistAuthorization": True},
            )
        wrong = key is not None
        return HTMLResponse(_DOCS_LOGIN_HTML.replace("{{msg}}", "접근 키가 올바르지 않습니다." if wrong else ""), status_code=401 if wrong else 200)


_DOCS_LOGIN_HTML = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>API 문서 — 접근 키</title>
<style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#000;color:#fff;font-family:system-ui,sans-serif}
form{background:rgba(255,255,255,.05);padding:28px;border-radius:20px;width:min(340px,90vw)}
h1{font-size:18px;margin:0 0 6px}p{color:rgba(235,235,245,.6);font-size:13px;margin:0 0 18px}
input{width:100%;box-sizing:border-box;height:40px;border-radius:10px;border:0;background:rgba(255,255,255,.08);color:#fff;padding:0 12px;font-size:14px}
button{margin-top:10px;width:100%;height:40px;border-radius:10px;border:0;background:#fff;color:#000;font-weight:600;cursor:pointer}
.err{color:#ff453a;font-size:12px;margin-top:10px;min-height:14px}</style></head>
<body><form method="get" action="/docs"><h1>API 문서</h1><p>팀에서 받은 접근 키를 입력하세요.</p>
<input name="key" type="password" placeholder="접근 키" autofocus required><button>열기</button>
<div class="err">{{msg}}</div></form></body></html>"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=settings.PORT)
