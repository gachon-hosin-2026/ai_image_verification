# API 주소(엔드포인트)를 처리하는 코드
# 1. 요청을 받아 검사하고, 무거운 분석은 스레드풀로 넘김. 그래서 여러 요청이 와도 서버가 안 멈춤
# 2. 결과를 DB 에 저장하고 표준 JSON 으로 돌려줌
from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import BASE_DIR, RESULTS_DIR, Settings, get_settings
from app.core.errors import AppError, ErrorCode
from app.core.security import read_upload_limited
from app.core.train_export import export_for_training
from app.db.database import SessionLocal
from app.db.models import Analysis, Feedback
from app.pipeline.orchestrator import ArtifactPaths, LoadedModels, PipelineUnavailableError, pipeline_signature, run_pipeline
from app.pipeline.stage0_preprocess import PreprocessResult, fetch_image_from_url, preprocess_bytes, simulate_sns_recompression
from app.schemas.analysis import (
    AnalysisResponse,
    AnalyzeUrlRequest,
    FeedbackRequest,
    FeedbackResponse,
    RecompressTestRequest,
    RecompressTestResponse,
    UserLabel,
)

router = APIRouter(prefix="/api/v1", tags=["analysis"])


# 공통 분석 로직 (스레드풀에서 실행)
# 1. 전처리 → 캐시 확인 → (없으면) 파이프라인 실행 → DB 저장
# 2. 캐시에 있으면 예전 결과의 점수를 cached=true 로 바로 돌려줌. 그래서 같은 이미지는 빠르게 응답
#    → 단, 검사번호·원본 사진은 이번 요청 몫으로 새로 만듦 (_from_cache). 예전 기록(다른 사람이 올린 것일 수 있음)의
#      검사번호·원본 주소를 돌려주지 않고, 예전 기록의 학습 동의도 바꾸지 않음 (보안 감사, 이슈 #116)
# 3. 저장할 때 result_json 에 "_pipeline"(분석 버전 + 단계 준비 여부)을 같이 넣음
#    → 캐시에서 꺼낸 결과의 _pipeline 이 지금 서버와 다르면 캐시를 쓰지 않고 다시 분석 (새 결과가 최신 캐시가 됨)
#    → 응답 형식·DB 구조는 그대로 (AnalysisResponse.model_validate 는 모르는 키 _pipeline 을 무시함)
def _analyze_sync(
    raw: bytes,
    *,
    settings: Settings,
    models: LoadedModels,
    source_type: str,
    source_url: str | None = None,
    parent_id: str | None = None,
    use_cache: bool = True,
    train_consent: bool = False,
) -> AnalysisResponse:
    started = time.perf_counter()
    pre = preprocess_bytes(raw, source_url=source_url)
    signature = pipeline_signature(models)

    with SessionLocal() as db:
        # 1) 캐시 확인
        if use_cache and settings.CACHE_MATCH != "off":
            key_col = Analysis.phash if settings.CACHE_MATCH == "phash" else Analysis.sha256
            key_val = pre.phash if settings.CACHE_MATCH == "phash" else pre.sha256
            hit = db.scalars(
                select(Analysis)
                .where(key_col == key_val, Analysis.mode == settings.mode, Analysis.source_type != "recompress")
                .order_by(Analysis.created_at.desc())
                .limit(1)
            ).first()
            if hit is not None and hit.result_json.get("_pipeline") == signature:
                analysis_id = str(uuid.uuid4())
                result = _from_cache(hit, pre.raw_bytes, analysis_id, pre.ext)
                result = result.model_copy(update={"latency_ms": int((time.perf_counter() - started) * 1000)})
                _save(db, analysis_id, result, pre, signature, settings=settings, source_type=source_type,
                      source_url=source_url, parent_id=parent_id, train_consent=train_consent)
                return result

        # 2) 파이프라인 실행
        analysis_id = str(uuid.uuid4())
        result = run_pipeline(pre, analysis_id, settings, models)
        result = result.model_copy(update={"latency_ms": int((time.perf_counter() - started) * 1000)})

        # 3) DB 저장
        _save(db, analysis_id, result, pre, signature, settings=settings, source_type=source_type,
              source_url=source_url, parent_id=parent_id, train_consent=train_consent)
        return result


# 캐시에 맞은 예전 기록으로 이번 요청의 결과 만들기
# 1. 점수·등급·수치·내역서는 예전 결과 그대로, 검사번호는 새 것(analysis_id), cached=true
# 2. 원본은 이번 요청이 올린 파일을 새 검사번호로 저장 → 예전 기록의 원본(EXIF 포함)은 주소가 나가지 않음
# 3. Grad-CAM·ELA·의심 영역 지도는 분석 결과 그림이라 새 검사번호 이름으로 복사 (파일이 없으면 건너뜀)
def _from_cache(hit: Analysis, raw_bytes: bytes, analysis_id: str, ext: str) -> AnalysisResponse:
    old = AnalysisResponse.model_validate(hit.result_json)
    paths = ArtifactPaths.for_id(analysis_id, ext)
    paths.original.write_bytes(raw_bytes)
    old_urls = old.visual_artifacts
    for url, dst in ((old_urls.gradcam_url, paths.gradcam), (old_urls.ela_url, paths.ela), (old_urls.ghost_url, paths.ghost)):
        src = RESULTS_DIR / Path(url).name if url else None
        if src is not None and dst is not None and src.is_file():
            shutil.copyfile(src, dst)
    ghost_saved = paths.ghost is not None and paths.ghost.is_file()
    return old.model_copy(update={"analysis_id": analysis_id, "cached": True, "visual_artifacts": paths.urls(ghost_saved)})


# 분석 1건을 DB 에 저장 (새 분석·캐시 재사용 공통)
def _save(
    db: Session,
    analysis_id: str,
    result: AnalysisResponse,
    pre: PreprocessResult,
    signature: dict,
    *,
    settings: Settings,
    source_type: str,
    source_url: str | None,
    parent_id: str | None,
    train_consent: bool,
) -> None:
    db.add(Analysis(
        id=analysis_id,
        mode=settings.mode,
        source_type=source_type,
        source_url=source_url,
        parent_id=parent_id,
        mime=pre.mime,
        width=pre.width,
        height=pre.height,
        sha256=pre.sha256,
        phash=pre.phash,
        train_consent=train_consent,
        original_path=(RESULTS_DIR / f"{analysis_id}_orig{pre.ext}").relative_to(BASE_DIR).as_posix(),
        authenticity_score=result.authenticity_score,
        grade=result.grade.value,
        manipulation_scope=result.manipulation_scope.value,
        latency_ms=result.latency_ms,
        result_json={**result.model_dump(mode="json"), "_pipeline": signature},
    ))
    db.commit()


# 스레드풀 실행 + 파이프라인 오류를 AppError 로 바꿈
# 1. 모델 없음 → 503 MODEL_NOT_READY / Stage 미구현 → 501 NOT_IMPLEMENTED (문구는 예전 그대로)
# 2. SecurityError·AppError 는 그대로 위로 보냄 → main.py 전역 핸들러가 {"error_code", "message"} 로 응답
# 3. 동시 분석 수 제한: 자리가 날 때까지 기다렸다가 실행 (대기 줄이 꽉 차면 503 SERVER_BUSY, core/concurrency.py)
async def _run(request: Request, func, *args, **kwargs):
    slots = getattr(request.app.state, "analysis_slots", None)
    try:
        if slots is None:
            return await run_in_threadpool(func, *args, **kwargs)
        async with slots.hold():
            return await run_in_threadpool(func, *args, **kwargs)
    except PipelineUnavailableError as e:
        raise AppError(str(e), code=ErrorCode.MODEL_NOT_READY) from e
    except NotImplementedError as e:
        raise AppError(f"{e} (개발 중에는 USE_MOCK_PIPELINE=true 로 실행하세요)", code=ErrorCode.NOT_IMPLEMENTED) from e


# 서버 시작 때 불러온 모델 묶음 꺼내기
def _models(request: Request) -> LoadedModels:
    return request.app.state.models


# POST /api/v1/analyze/image — 이미지 파일 분석
@router.post("/analyze/image", response_model=AnalysisResponse, summary="이미지 파일 분석")
async def analyze_image(
    request: Request,
    file: UploadFile = File(..., description="JPEG/PNG/WEBP, 최대 20MB"),
    train_consent: bool = Form(False, description="학습 데이터 활용 동의 (선택)"),
):
    settings = get_settings()
    raw = await read_upload_limited(file, settings.max_upload_bytes)
    return await _run(
        request, _analyze_sync, raw, settings=settings, models=_models(request), source_type="upload", train_consent=train_consent
    )


# POST /api/v1/analyze/url — URL 에서 이미지 추출 후 분석
def _analyze_url_sync(url: str, settings: Settings, models: LoadedModels, train_consent: bool) -> AnalysisResponse:
    raw, image_url = fetch_image_from_url(url, settings.max_upload_bytes, settings.URL_FETCH_TIMEOUT_SEC)
    return _analyze_sync(
        raw, settings=settings, models=models, source_type="url", source_url=image_url, train_consent=train_consent
    )


# URL 분석 API (기사·게시글 주소 → 대표 이미지를 받아 분석)
@router.post("/analyze/url", response_model=AnalysisResponse, summary="URL 이미지 추출 & 분석")
async def analyze_url(request: Request, body: AnalyzeUrlRequest):
    return await _run(request, _analyze_url_sync, str(body.url), get_settings(), _models(request), body.train_consent)


# POST /api/v1/analyze/recompress-test — SNS 재압축 스트레스 테스트
# 1. 저장해 둔 원본을 50% 축소 + JPEG 75 로 재압축
# 2. 다시 분석해서 원본 점수와 나란히 비교. 그래서 SNS 공유 후에도 판정이 버티는지 확인 가능
def _recompress_sync(analysis_id: str, settings: Settings, models: LoadedModels) -> RecompressTestResponse:
    with SessionLocal() as db:
        row = db.get(Analysis, analysis_id)
        if row is None:
            raise AppError("해당 analysis_id 의 분석 기록을 찾을 수 없습니다.", code=ErrorCode.ANALYSIS_NOT_FOUND)
        original = AnalysisResponse.model_validate(row.result_json).model_copy(update={"cached": False})
        orig_path = Path(row.original_path)
        parent_consent = row.train_consent

    if not orig_path.is_absolute():
        orig_path = BASE_DIR / orig_path
    if not orig_path.exists():
        raise AppError("원본 이미지 파일이 삭제되어 재압축 테스트를 할 수 없습니다.", code=ErrorCode.ORIGINAL_GONE)

    recompressed_bytes = simulate_sns_recompression(orig_path.read_bytes(), scale=0.5, quality=75)
    recompressed = _analyze_sync(
        recompressed_bytes, settings=settings, models=models,
        source_type="recompress", parent_id=analysis_id, use_cache=False, train_consent=parent_consent,
    )
    return RecompressTestResponse(
        analysis_id=analysis_id,
        original_score=original.authenticity_score,
        recompressed_score=recompressed.authenticity_score,
        score_diff=recompressed.authenticity_score - original.authenticity_score,
        original=original,
        recompressed=recompressed,
    )


# SNS 재압축 테스트 API (저장된 원본을 축소·재압축해서 다시 분석)
@router.post("/analyze/recompress-test", response_model=RecompressTestResponse, summary="SNS 재압축 스트레스 테스트")
async def recompress_test(request: Request, body: RecompressTestRequest):
    return await _run(request, _recompress_sync, body.analysis_id, get_settings(), _models(request))


# POST /api/v1/feedback — 사용자 피드백(설문) 저장 (나중에 재학습 데이터로 사용)
# 1. 설문 답(도구, 경로, 결과 평가, 동의)은 feedbacks.answers 에 저장. 도구는 AI 또는 일부 편집을 골랐을 때만 남김
# 2. train_consent=true 이면 분석 기록에 동의 표시 + 학습 데이터 폴더로 복사 (core/train_export.py)
#    → 복사가 안 돼도(설정 없음, URL 분석, 실패) 피드백 저장은 성공. 응답의 saved_for_training 으로 알려줌
# 3. 복사에 성공하면 설문 답에 exported=true 를 남김 → 나중에 드라이브로 보낸 사진만 골라 셀 수 있음
def _feedback_sync(body: FeedbackRequest, settings: Settings) -> FeedbackResponse:
    with SessionLocal() as db:
        row = db.get(Analysis, body.analysis_id)
        if row is None:
            raise AppError("해당 analysis_id 의 분석 기록을 찾을 수 없습니다.", code=ErrorCode.ANALYSIS_NOT_FOUND)
        ai_like = body.user_label in (UserLabel.AI, UserLabel.EDITED)
        answers = {
            "generator": body.generator.value if body.generator and ai_like else None,
            "route": body.route.value if body.route else None,
            "result_check": body.result_check.value if body.result_check else None,
            "train_consent": body.train_consent,
        }
        fb = Feedback(analysis_id=row.id, user_label=body.user_label.value, comment=body.comment, answers=answers)
        db.add(fb)
        if body.train_consent:
            row.train_consent = True
        db.commit()
        saved = body.train_consent and export_for_training(settings.TRAIN_EXPORT_DIR, row, fb)
        if saved:
            fb.answers = {**answers, "exported": True}  # 새 dict 로 바꿔 넣어야 SQLAlchemy 가 바뀐 걸 알아챔
            db.commit()
        return FeedbackResponse(feedback_id=fb.id, analysis_id=fb.analysis_id, status="received", saved_for_training=saved)


# 사용자 피드백 저장 API
@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED, summary="사용자 피드백 제출")
async def submit_feedback(body: FeedbackRequest):
    return await run_in_threadpool(_feedback_sync, body, get_settings())


# GET /api/v1/analysis/{analysis_id} — 검사번호로 예전 분석 결과 다시 보기
# 1. 화면의 [검사번호로 찾기] 와 [리포트 링크 복사] 로 연 주소(/?id=검사번호)가 이 API 로 결과를 불러옴
# 2. DB 에 저장해 둔 응답 JSON(result_json)을 그대로 돌려줌 → 다시 분석하지 않음 (latency_ms 도 처음 분석 때 값)
# 3. 검사번호는 UUID 형식만 받음 (아니면 422). 없는 번호면 404 ANALYSIS_NOT_FOUND
# 4. 다른 API 와 같이 접근 키가 필요함 (main.py 의 require_access_key)
def _get_analysis_sync(analysis_id: str) -> AnalysisResponse:
    with SessionLocal() as db:
        row = db.get(Analysis, analysis_id)
        if row is None:
            raise AppError("해당 검사번호의 분석 기록을 찾을 수 없습니다.", code=ErrorCode.ANALYSIS_NOT_FOUND)
        return AnalysisResponse.model_validate(row.result_json)


# 검사번호로 결과 조회 API
@router.get("/analysis/{analysis_id}", response_model=AnalysisResponse, summary="검사번호로 분석 결과 조회")
async def get_analysis(analysis_id: uuid.UUID):
    return await run_in_threadpool(_get_analysis_sync, str(analysis_id))
