# 분석 전체 흐름을 순서대로 실행하는 코드 (Stage 0 → 5)
# 1. USE_MOCK_PIPELINE=true 면 Mock 결과를 만듦: 점수는 가짜, 구현된 EXIF·FFT·ELA(Stage 1·2)는 진짜로 계산
#    딥러닝(Stage 3)은 MOCK_STAGE3=true + 모델 파일이 있을 때만 진짜, 아니면 가짜
#    그래서 AI 모델 없이도 프론트엔드 개발과 구현된 단계 확인이 가능
# 2. false 면 Stage 1~5 를 차례로 호출해 실제 점수를 계산함
# 3. CPU 를 많이 쓰므로 API 쪽에서 run_in_threadpool 로 호출함. 그래서 분석 중에도 서버가 멈추지 않음
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import RESULTS_DIR, Settings
from app.pipeline import stage1_metadata, stage2_forensics, stage3_model, stage4_ensemble, stage5_report
from app.pipeline.stage0_preprocess import PreprocessResult
from app.schemas.analysis import (
    AnalysisResponse,
    BreakdownItem,
    Grade,
    ManipulationScope,
    Metrics,
    VisualArtifacts,
)

STATIC_PREFIX = "/static/results"
DISPLAY_MAX_SIDE = 1024  # 화면 표시용 이미지 최대 크기 (분석에는 사용 안 함)

# 준비 안 된 딥러닝 줄 문구 (Mock 내역서)
# 1. 딥러닝 모델을 안 불러왔을 때 딥러닝 줄은 0점 + 이 문구 → 가짜 점수가 진짜 근거처럼 보이지 않음
DETAIL_DL_NOT_READY = "기능 구현 안됨 (AI 모델 연결 전)"
DETAIL_DL_FAILED = "딥러닝 분석 실패 (중립 처리)"  # 모델은 불러왔지만 추론 중 오류가 난 경우

# 추론 실패 시 실사 확률 (중립)
# 1. 모델은 불러왔는데 추론이 실패하면 dl_human_prob = 0.5 → 화면에 가짜 값이 진짜 모델 결과처럼 나오지 않음
DL_NEUTRAL_PROB = 0.5

# 분석 버전 (캐시용)
# 1. 분석 결과(수치·판정·이미지)가 바뀌는 변경을 하면 1 씩 올림 → 예전 버전으로 저장된 캐시는 쓰지 않고 다시 분석
# 2. 1 = EXIF 회전 보정 + Mock 에서 실제 단계 연결 + ELA 저장 방향 계산 (feat/frontend-real-stages)
# 3. 2 = ELA 의심 영역 지도(ghost_url) 추가 (feat/forensics-ela-ghost, 점수·수치는 그대로)
# 4. 3 = 의심 영역 지도 표시 방식 변경 (z≥3 · 8블록 이상 덩어리만 · 최소 불투명도 0.35, 점수·수치는 그대로)
# 5. 4 = 의심 영역 지도 반복 무늬 보정(MAD 하한) + 24MP 초과 사진은 ghost 건너뜀 (점수·수치는 그대로)
# 6. 5 = Stage 3 전처리를 새 규칙으로 (짧은 변 288 → 가운데 256 → 224, exp004~exp013 모델용)
# 7. 6 = FFT 판정 2단계(-5/-3) + 기준값 0.03 → 0.015·0.0071 (feat/forensics-fft-threshold, 내역서의 감점, 문구가 바뀜)
# 8. 7 = 실제 모드 Stage 4 dl 방식(딥러닝 점수 + 메타데이터 가감점) + Stage 5 조작 범위 판정 (feat/stage4-5-demo)
# 9. 8 = 의심 영역 지도에 DQ 결합 (그림만 바뀜, 점수·수치 그대로)
# 10. 9 = FFT 내역서 판정 끔 (delta 항상 0, 수치만 표시 문구, feat/forensics-fft-spectrum, 이슈 #71)
#     → 점수는 모든 방식에서 그대로. 바뀌는 건 내역서 FFT 줄 (Mock·meta 의 delta −5/−3 → 0, 모든 방식의 문구)
# 11. 10 = 의심 영역 지도 결합 덩어리 기준 8 → 12 블록 (feat/forensics-ela-precision, 그림만 바뀜, 점수·수치 그대로)
# 12. 11 = 의심 영역 지도: DQ 흔적 없음(표본은 충분한데 이중 압축 무늬 없음, 대개 고품질 한 번 저장)이면 칠하지 않음
#     (fix/forensics-ghost-single-jpeg, 이슈 #73, 그림만 바뀜, 점수·수치 그대로)
# 13. 12 = Stage 1: EXIF Software 에 편집 프로그램이 있으면 카메라 +1 대신 중립 + 편집 문구
#     (fix/stage1-editing-no-camera-bonus, 카메라 EXIF + 편집 흔적 사진의 점수·meta_status_code·내역서 EXIF 줄이 바뀜)
# 14. 13 = 의심 영역 지도: 칠할 곳이 없으면 그림을 만들지 않음, DQ 흔적 없음이면 ghost 점수 계산 안 함
#     (fix/forensics-empty-ghost, 이슈 #79, 그림·ghost_url 만 바뀜, 점수·수치 그대로)
# 15. 14 = Stage 1: 삼성 갤러리 편집 흔적(SEF PhotoEditor_Re_Edit_Data)이 있으면 카메라 +1 대신 중립 + 삼성 편집 문구
#     (fix/stage1-samsung-edit, 이슈 #83, 갤러리 편집본의 점수·meta_status_code·내역서 EXIF 줄이 바뀜)
# 16. 15 = Stage 3 모델 exp013 → exp023 (최신 생성기·앱 사진 학습, ml/experiments/reports/exp014-023_dl.md)
#     (feat/stage3-exp023, 입력·출력 형식 그대로, dl_human_prob·점수·판정·히트맵이 바뀜)
# 17. 16 = Stage 1: Credit 칸에 애플·구글 AI 편집 문구만 있고 IPTC AI 표시가 없으면 카메라 +1 대신 중립 + Credit 문구
#     (fix/stage1-credit-ai-edit, 이슈 #94, 그런 사진의 점수·meta_status_code·내역서 EXIF 줄이 바뀜)
# models/detector.onnx 만 바꿀 때는 올리지 않아도 됨 → 캐시 서명에 모델 지문이 들어가서 예전 모델 결과를 다시 쓰지 않음 (pipeline_signature, #110)
PIPELINE_VERSION = 16

# 경고 로그 (Mock 딥러닝 추론 실패 등)
logger = logging.getLogger(__name__)


# 분석 단계별 준비 여부 (한 곳에서 계산)
# 1. /health 의 stages 로 나감 → 프론트가 False 인 단계의 줄·수치·Grad-CAM 탭을 "기능 구현 안됨" 으로 가림
# 2. dl(딥러닝) = 서버 시작 때 모델을 실제로 불러왔는지 (Mock 은 MOCK_STAGE3=true + 파일 있음일 때만)
#    → 설정·파일 상태가 그대로 화면에 반영됨
# 3. fft(#19)·ela·exif 는 구현 완료라 항상 True
def stage_ready(models: "LoadedModels | None") -> dict[str, bool]:
    return {
        "dl": models is not None and models.onnx_session is not None,
        "fft": True,
        "ela": True,
        "exif": True,
    }


# 지금 서버의 분석 조건 (캐시 비교용)
# 1. 분석 버전 + 단계 준비 여부 → API 가 결과를 저장할 때 result_json 의 "_pipeline" 에 같이 넣음
# 2. 캐시에서 꺼낸 결과의 _pipeline 이 이것과 다르면 다시 분석
#    → 예전 결과(_pipeline 없음)·버전 올림·MOCK_STAGE3 켜고 끈 경우(dl 준비 여부)·점수 방식(SCORE_MODE) 바꾼 경우 모두 새로 계산됨
# 3. 딥러닝 모델 지문(stage3_model.fingerprint)·메타 분류기 이름도 넣음
#    → detector.onnx 나 분류기 파일만 바꾸고 PIPELINE_VERSION 을 안 올려도 예전 모델 결과가 캐시에서 나가지 않음
#    → 지문이 들어가기 전 결과(_pipeline 에 detector 없음)는 한 번 다시 분석됨
def pipeline_signature(models: "LoadedModels | None") -> dict:
    sig = {"version": PIPELINE_VERSION, "stages": stage_ready(models)}
    if models is not None and models.score_mode != stage4_ensemble.SCORE_MODE_DL:
        sig["score"] = models.score_mode
        if models.meta_classifier is not None:
            sig["meta"] = models.meta_classifier.info.get("name", "")
    if models is not None and models.detector_fp is not None:
        sig["detector"] = models.detector_fp
    return sig


# Production 모드인데 모델이 안 불러와졌을 때 쓰는 오류 (→ 503)
class PipelineUnavailableError(RuntimeError):
    pass


# 서버 시작 때 한 번만 불러온 모델 보관함 (app.state.models)
# 1. score_mode: 실제 모드 점수 방식 (dl / meta, config.SCORE_MODE). meta 일 때만 메타 분류기가 필요함
@dataclass
class LoadedModels:
    onnx_session: Any = None
    meta_classifier: Any = None
    score_mode: str = stage4_ensemble.SCORE_MODE_DL
    detector_fp: list[float] | None = None  # 불러온 딥러닝 모델 지문 (캐시 서명용, main.py 가 채움)

    # 실제 분석을 할 수 있는지
    # 1. ONNX 모델은 항상 필요, 메타 분류기는 meta 모드일 때만 필요
    @property
    def ready(self) -> bool:
        if self.onnx_session is None:
            return False
        return self.score_mode != stage4_ensemble.SCORE_MODE_META or self.meta_classifier is not None


# 분석 1건의 결과 이미지 경로 (원본 / Grad-CAM / ELA / ELA 의심 영역 지도)
# 1. ghost 는 기본값 None → 기존처럼 세 경로만 넣어 만들어도 동작 (그때는 의심 영역 지도를 만들지 않음)
# 2. ghost 이미지는 화면 표시 전용이라 JPEG({id}_ghost.jpg) → 12MP 기준 PNG 10~15MB 대신 1.4~2.2MB
@dataclass
class ArtifactPaths:
    original: Path
    gradcam: Path
    ela: Path
    ghost: Path | None = None

    # 분석 ID 로 결과 이미지 경로 만들기
    @classmethod
    def for_id(cls, analysis_id: str, ext: str) -> "ArtifactPaths":
        return cls(
            original=RESULTS_DIR / f"{analysis_id}_orig{ext}",
            gradcam=RESULTS_DIR / f"{analysis_id}_gradcam.png",
            ela=RESULTS_DIR / f"{analysis_id}_ela.png",
            ghost=RESULTS_DIR / f"{analysis_id}_ghost.jpg",
        )

    # 화면용 이미지 주소
    # 1. ghost_url 은 Stage 2 가 실제로 저장했을 때(ghost_saved=True)만 → 아니면 None (화면에서 탭을 숨김)
    def urls(self, ghost_saved: bool = False) -> VisualArtifacts:
        return VisualArtifacts(
            original_url=f"{STATIC_PREFIX}/{self.original.name}",
            gradcam_url=f"{STATIC_PREFIX}/{self.gradcam.name}",
            ela_url=f"{STATIC_PREFIX}/{self.ela.name}",
            ghost_url=f"{STATIC_PREFIX}/{self.ghost.name}" if ghost_saved and self.ghost is not None else None,
        )


# 분석 1건 실행
# 1. 원본을 재인코딩 없이 그대로 저장. 그래서 재압축 테스트 때 진짜 원본을 다시 쓸 수 있음
# 2. Mock / Production 중 하나로 분기
# 3. latency_ms 와 cached 는 API 쪽에서 채움
def run_pipeline(
    pre: PreprocessResult,
    analysis_id: str,
    settings: Settings,
    models: LoadedModels,
) -> AnalysisResponse:
    paths = ArtifactPaths.for_id(analysis_id, pre.ext)
    paths.original.write_bytes(pre.raw_bytes)

    if settings.USE_MOCK_PIPELINE:
        return _run_mock(pre, analysis_id, settings, paths, models)
    return _run_production(pre, analysis_id, models, paths)


# Production 경로
# 1. Stage 1, 2 는 원본 그대로, Stage 3 은 원본을 학습 때와 같은 방식으로 줄여서 씀 (Dual-Path, stage3_model.prepare_input)
# 2. 수치를 모아 Stage 4 로 점수, Stage 5 로 범위·설명 생성
# 3. 점수 방식: dl = 딥러닝 점수 + Stage 1 가감점 / meta = 메타 분류기 (stage4_ensemble 설명)
def _run_production(pre: PreprocessResult, analysis_id: str, models: LoadedModels, paths: ArtifactPaths) -> AnalysisResponse:
    if not models.ready:
        raise PipelineUnavailableError("AI 모델이 로드되지 않았습니다. models/ 폴더의 가중치 파일을 확인하세요.")

    meta = stage1_metadata.analyze_metadata(pre.raw_bytes, pre.exif_bytes, pre.mime)            # 원본 경로
    forensics = stage2_forensics.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, paths.ela, paths.ghost)  # 원본 경로
    model = stage3_model.run_model(models.onnx_session, pre.model_tensor, pre.original_rgb, paths.gradcam)  # 리사이즈 경로

    features = {
        "dl_human_prob": model.dl_human_prob,
        "fft_hf_ratio": forensics.fft_hf_ratio,
        "fft_slope": forensics.fft_slope,
        "ela_mean": forensics.ela_mean,
        "ela_std": forensics.ela_std,
        "ela_top5_concentration": forensics.ela_top5_concentration,
        "meta_status_code": float(meta.status_code),
    }
    use_meta = models.score_mode == stage4_ensemble.SCORE_MODE_META
    ensemble = stage4_ensemble.compute_score(
        features, models.meta_classifier if use_meta else None, meta_delta=meta.score_delta
    )
    report = stage5_report.build_report(ensemble, model, forensics, meta)

    return AnalysisResponse(
        analysis_id=analysis_id,
        cached=False,
        authenticity_score=ensemble.authenticity_score,
        grade=ensemble.grade,
        manipulation_scope=report.manipulation_scope,
        latency_ms=0,
        metrics=Metrics(**{**features, "meta_status_code": meta.status_code}),
        breakdown=report.breakdown,
        visual_artifacts=paths.urls(forensics.ghost_image_path is not None),
    )


# Mock 경로에서 쓰는 고정값 (명세서 예시 JSON 과 동일)
# 1. 지금은 dl_human_prob 만 이 값(또는 hash 점수)을 씀 → 나머지 수치는 _run_mock 에서 진짜 Stage 1·2 값으로 덮어씀
_SAMPLE_METRICS = Metrics(
    dl_human_prob=0.31, fft_hf_ratio=0.142, fft_slope=-1.85,
    ela_mean=4.2, ela_std=18.4, ela_top5_concentration=0.22, meta_status_code=0,
)

# Mock 등급 → 조작 범위
# 1. Mock 경로는 Stage 5 를 부르지 않고 등급으로 범위를 정함 → 가짜 점수와 범위가 서로 어긋나지 않음
_GRADE_TO_SCOPE = {
    Grade.SAFE_LIKELY_REAL: ManipulationScope.LIKELY_AUTHENTIC,
    Grade.CAUTION_EDITED_OR_RECOMPRESSED: ManipulationScope.LOCAL_EDIT_SUSPECTED,
    Grade.WARNING_AI_SUSPECTED: ManipulationScope.GLOBAL_AI_GENERATED,
    Grade.DANGER_HIGHLY_LIKELY_AI: ManipulationScope.GLOBAL_AI_GENERATED,
}


# Mock 결과 만들기
# 1. 점수·등급·범위는 가짜: fixed 모드 = 항상 38점 / hash 모드 = 이미지마다 다른 점수(같은 이미지는 같은 점수)
# 2. 구현된 단계는 진짜로 계산: Stage 1(EXIF·C2PA)·Stage 2(FFT·ELA) → 내역서 줄·수치·ELA 이미지가 실제 결과
# 3. 딥러닝(Stage 3)은 서버 시작 때 모델을 불러왔을 때만 진짜 (MOCK_STAGE3=true + 파일 있음, main.py)
#    → 불러왔으면 딥러닝 줄·dl_human_prob·Grad-CAM 히트맵이 실제 모델 결과
#    → 아니면 딥러닝 줄 0점 + "기능 구현 안됨", dl_human_prob·Grad-CAM 은 가짜 ("MOCK" 표시, 화면에서 가림)
#    → 불러왔는데 추론이 실패하면 딥러닝 줄 "분석 실패" 0점 + dl_human_prob 0.5(중립) + 가짜 히트맵
# 4. 가짜 점수와 진짜 단계 점수가 섞여서 내역서 합계가 (점수 − 100) 과 맞지 않음 → 화면에 "임시 점수" 로 표시
# 5. Production 경로(_run_production)는 이 함수와 상관없음
def _run_mock(
    pre: PreprocessResult,
    analysis_id: str,
    settings: Settings,
    paths: ArtifactPaths,
    models: LoadedModels | None = None,
) -> AnalysisResponse:
    if settings.MOCK_SCORE_MODE == "hash":
        score = int(pre.phash, 16) % 101  # 같은 이미지는 항상 같은 점수
        dl_human_prob = round(score / 100, 2)
    else:
        score = 38  # 명세서 예시값
        dl_human_prob = _SAMPLE_METRICS.dl_human_prob
    grade = stage4_ensemble.score_to_grade(score)

    meta = stage1_metadata.analyze_metadata(pre.raw_bytes, pre.exif_bytes, pre.mime)                    # 원본 경로
    forensics = stage2_forensics.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, paths.ela, paths.ghost)  # 진짜 ELA·의심 영역 이미지 저장

    dl_row = BreakdownItem(factor="딥러닝 시각 패턴 분석", delta=0, detail=DETAIL_DL_NOT_READY)
    model = _mock_stage3(models, pre, paths)
    if model is not None:
        dl_human_prob = model.dl_human_prob
        dl_row = BreakdownItem(factor="딥러닝 시각 패턴 분석", delta=model.dl_delta, detail=model.dl_detail)
    elif models is not None and models.onnx_session is not None:
        dl_human_prob = DL_NEUTRAL_PROB  # 추론 실패 → 가짜 값 대신 중립
        dl_row = BreakdownItem(factor="딥러닝 시각 패턴 분석", delta=0, detail=DETAIL_DL_FAILED)

    metrics = _SAMPLE_METRICS.model_copy(update={
        "dl_human_prob": dl_human_prob,
        "fft_hf_ratio": forensics.fft_hf_ratio,
        "fft_slope": forensics.fft_slope,
        "ela_mean": forensics.ela_mean,
        "ela_std": forensics.ela_std,
        "ela_top5_concentration": forensics.ela_top5_concentration,
        "meta_status_code": meta.status_code,
    })

    return AnalysisResponse(
        analysis_id=analysis_id,
        cached=False,
        authenticity_score=score,
        grade=grade,
        manipulation_scope=_GRADE_TO_SCOPE[grade],
        latency_ms=0,
        metrics=metrics,
        breakdown=[
            dl_row,
            BreakdownItem(factor="FFT 고주파 스펙트럼", delta=forensics.fft_delta, detail=forensics.fft_detail),
            BreakdownItem(factor="ELA 압축 잔차", delta=forensics.ela_delta, detail=forensics.ela_detail),
            BreakdownItem(factor="EXIF 메타데이터", delta=meta.score_delta, detail=meta.detail),
        ],
        visual_artifacts=paths.urls(forensics.ghost_image_path is not None),
    )


# Mock 모드의 딥러닝(Stage 3) 실행 → ModelResult 또는 None
# 1. 서버 시작 때 모델을 불러왔으면(models.onnx_session) 진짜로 추론 → 히트맵이 paths.gradcam 에 저장됨
# 2. 모델이 없으면 가짜 히트맵("MOCK")을 저장하고 None → 딥러닝 줄은 "기능 구현 안됨"
# 3. 추론 중 예외가 나면 경고 로그 + 가짜 히트맵 + None → Mock 분석이 500 으로 멈추지 않음 (딥러닝 줄은 "분석 실패")
def _mock_stage3(models: LoadedModels | None, pre: PreprocessResult, paths: ArtifactPaths) -> "stage3_model.ModelResult | None":
    if models is not None and models.onnx_session is not None:
        try:
            return stage3_model.run_model(models.onnx_session, pre.model_tensor, pre.original_rgb, paths.gradcam)
        except Exception:
            logger.warning("Mock 딥러닝 추론 실패 → 가짜 히트맵으로 계속", exc_info=True)
    _write_mock_gradcam(pre.original_rgb, paths.gradcam)
    return None


# Mock 가짜 이미지 만들기
# 화면 표시용 축소본 (분석용이 아니라서 리사이즈 허용)
def _display_bgr(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(1.0, DISPLAY_MAX_SIDE / max(h, w))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if s < 1.0:
        bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return bgr


# 이미지 왼쪽 위에 "MOCK" 글자 찍기
def _stamp_mock(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max(0.5, w / 640)
    thick = max(1, int(2 * scale))
    cv2.putText(img, "MOCK", (int(10 * scale), int(40 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, "MOCK", (int(10 * scale), int(40 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return img


# 가짜 Grad-CAM: 가운데쯤 둥근 히트맵을 원본 위에 겹침
def _write_mock_gradcam(rgb: np.ndarray, out: Path) -> None:
    base = _display_bgr(rgb)
    h, w = base.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, sx, sy = w * 0.55, h * 0.45, w * 0.25, h * 0.25
    heat = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) / 2)
    heat_u8 = (heat / heat.max() * 255).astype(np.uint8)
    overlay = cv2.addWeighted(base, 0.55, cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), 0.45, 0)
    stage3_model.imwrite(out, _stamp_mock(overlay))


# 가짜 ELA: 윤곽선을 강조한 흑백 이미지 (실제 ELA 아님)
# 1. 지금은 명세서 예시 JSON 의 sample_ela.png 만들 때만 씀 → Mock 분석은 진짜 ELA(Stage 2)를 저장함
def _write_mock_ela(rgb: np.ndarray, out: Path) -> None:
    gray = cv2.cvtColor(_display_bgr(rgb), cv2.COLOR_BGR2GRAY)
    edges = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3), alpha=3.0)
    stage3_model.imwrite(out, _stamp_mock(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)))


# 명세서 예시 JSON 의 sample_* 이미지 주소가 실제로 열리도록 샘플 생성
def ensure_sample_artifacts() -> None:
    orig = RESULTS_DIR / "sample_orig.jpg"
    if orig.exists():
        return
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.stack([(xx * 255 // w), (yy * 255 // h), np.full_like(xx, 160)], axis=-1).astype(np.uint8)
    stage3_model.imwrite(orig, _stamp_mock(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
    _write_mock_gradcam(rgb, RESULTS_DIR / "sample_gradcam.png")
    _write_mock_ela(rgb, RESULTS_DIR / "sample_ela.png")
