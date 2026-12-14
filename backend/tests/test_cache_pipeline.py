# 캐시와 분석 버전 테스트 — 분석 조건(_pipeline)이 지금 서버와 다르면 캐시를 쓰지 않고 다시 분석하는지
# 1. _analyze_sync 를 직접 부르고 설정은 Settings(CACHE_MATCH="sha256") 로 테스트 안에서 정함 (conftest 기본은 캐시 꺼짐)
#    → 테스트마다 시드가 다른 JPEG 를 써서 서로의 캐시에 걸리지 않음
# 2. client 픽스처는 서버 시작(lifespan)으로 테스트 DB 표를 만들기 위해서만 씀
# 3. 실행: backend 폴더에서 python -m pytest tests/test_cache_pipeline.py -q
import io

import numpy as np
import pytest
from PIL import Image

from app.api.v1.analyze import _analyze_sync
from app.core.config import BASE_DIR, RESULTS_DIR, Settings
from app.db.database import SessionLocal
from app.db.models import Analysis
from app.pipeline import orchestrator
from app.pipeline.orchestrator import LoadedModels, pipeline_signature
from app.schemas.analysis import AnalysisResponse


# 캐시를 켠 테스트용 설정 (.env 와 상관없이 여기서 정한 값만 씀)
def _settings() -> Settings:
    return Settings(USE_MOCK_PIPELINE=True, MOCK_STAGE3=False, MOCK_SCORE_MODE="fixed", CACHE_MATCH="sha256")


# 테스트마다 다른 JPEG 바이트 (시드 고정)
def _jpeg(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


# API 를 거치지 않고 분석 함수만 바로 실행
def _analyze(raw: bytes, models: LoadedModels | None = None) -> AnalysisResponse:
    return _analyze_sync(raw, settings=_settings(), models=models or LoadedModels(), source_type="upload")


# client 를 먼저 띄워 DB 테이블을 만들어 둠 (모든 테스트에 자동 적용)
@pytest.fixture(autouse=True)
def _db_ready(client):
    yield


# 1. 같은 조건으로 다시 분석 → 캐시 사용(점수 그대로, 검사번호는 새 것) + 저장된 결과에 지금 서버의 _pipeline 이 들어 있음
def test_same_signature_uses_cache():
    raw = _jpeg(101)
    first = _analyze(raw)
    second = _analyze(raw)
    assert (first.cached, second.cached) == (False, True)
    assert second.analysis_id != first.analysis_id
    assert (second.authenticity_score, second.grade) == (first.authenticity_score, first.grade)
    with SessionLocal() as db:
        row = db.get(Analysis, first.analysis_id)
        assert row.result_json["_pipeline"] == pipeline_signature(LoadedModels())


# 2. 분석 버전이 바뀜 → 다시 분석 (새 id), 그 다음은 새 결과가 캐시로 쓰임
def test_version_change_reanalyzes(monkeypatch):
    raw = _jpeg(102)
    first = _analyze(raw)
    monkeypatch.setattr(orchestrator, "PIPELINE_VERSION", orchestrator.PIPELINE_VERSION + 1)
    second = _analyze(raw)
    third = _analyze(raw)
    assert (second.cached, third.cached) == (False, True)
    assert second.analysis_id != first.analysis_id
    assert third.authenticity_score == second.authenticity_score


# 3. _pipeline 이 없는 예전 결과 → 다시 분석
def test_old_result_without_pipeline_reanalyzes():
    raw = _jpeg(103)
    first = _analyze(raw)
    with SessionLocal() as db:
        row = db.get(Analysis, first.analysis_id)
        row.result_json = {k: v for k, v in row.result_json.items() if k != "_pipeline"}
        db.commit()
    second = _analyze(raw)
    assert second.cached is False
    assert second.analysis_id != first.analysis_id


# 4. 단계 준비 여부가 바뀜 (MOCK_STAGE3 를 켜서 딥러닝 모델이 올라간 경우) → 다시 분석
def test_stage_change_reanalyzes(monkeypatch):
    raw = _jpeg(104)
    first = _analyze(raw)
    # 진짜 모델 없이 "모델이 있음" 상태만 만듦 → 추론은 실패해서 중립 처리 (이 테스트는 캐시 여부만 봄)
    second = _analyze(raw, LoadedModels(onnx_session=object()))
    assert second.cached is False
    assert second.analysis_id != first.analysis_id


# 5. 저장된 result_json(_pipeline 포함)을 그대로 응답 형식으로 읽어도 됨 (재압축 테스트가 이렇게 읽음)
def test_model_validate_ignores_pipeline():
    raw = _jpeg(105)
    first = _analyze(raw)
    with SessionLocal() as db:
        row = db.get(Analysis, first.analysis_id)
        parsed = AnalysisResponse.model_validate(row.result_json)
    assert "_pipeline" not in parsed.model_dump()
    assert parsed.analysis_id == first.analysis_id


# 딥러닝 모델 지문만 바뀌어도(detector.onnx 교체, 버전은 그대로) 다시 분석 → 예전 모델 결과를 캐시에서 내보내지 않음
def test_detector_change_reanalyzes():
    raw = _jpeg(41)
    old, new = LoadedModels(detector_fp=[0.1, 0.2]), LoadedModels(detector_fp=[0.3, 0.2])
    first = _analyze(raw, old)
    assert _analyze(raw, old).cached is True
    second = _analyze(raw, new)
    assert second.cached is False
    assert pipeline_signature(new)["detector"] == [0.3, 0.2]
    assert "detector" not in pipeline_signature(LoadedModels())


# 6. 캐시에 맞아도 예전 기록의 검사번호·원본 주소를 돌려주지 않음 (다른 사람이 올린 사진일 수 있음, 이슈 #116)
#    → 새 검사번호로 DB 기록과 원본 파일을 따로 만들고, 결과 그림 주소도 새 검사번호 이름
def test_cache_hit_gets_own_record():
    raw = _jpeg(106)
    first = _analyze(raw)
    second = _analyze(raw)
    assert second.cached is True
    for url in (second.visual_artifacts.original_url, second.visual_artifacts.gradcam_url, second.visual_artifacts.ela_url):
        assert second.analysis_id in url and first.analysis_id not in url
        assert (RESULTS_DIR / url.rsplit("/", 1)[-1]).is_file()
    with SessionLocal() as db:
        row = db.get(Analysis, second.analysis_id)
        assert row is not None and row.result_json["analysis_id"] == second.analysis_id
        assert (BASE_DIR / row.original_path).read_bytes() == raw


# 7. 캐시에 맞은 요청이 학습에 동의해도 예전 기록의 동의는 그대로 (자기 기록에만 동의 표시, 이슈 #116)
def test_cache_hit_consent_stays_on_own_record():
    raw = _jpeg(107)
    first = _analyze(raw)
    second = _analyze_sync(raw, settings=_settings(), models=LoadedModels(), source_type="upload", train_consent=True)
    with SessionLocal() as db:
        assert db.get(Analysis, first.analysis_id).train_consent is False
        assert db.get(Analysis, second.analysis_id).train_consent is True
