# Stage 5 — 조작 범위 판정 + 점수 설명(breakdown) 코드
# 1. 전체가 AI 생성인지(GLOBAL) / 일부만 편집인지(LOCAL) / 실사인지 판정함
# 2. 각 단계 점수를 신용점수처럼 항목별로 정리함. 그래서 사용자가 "왜 이 점수인지" 알 수 있음
from __future__ import annotations

from dataclasses import dataclass

from app.pipeline.stage1_metadata import MetadataResult
from app.pipeline.stage2_forensics import DETAIL_ELA_LOCAL, DETAIL_FFT_VALUES_ONLY, ForensicsResult
from app.pipeline.stage3_model import ModelResult
from app.pipeline.stage4_ensemble import EnsembleResult
from app.schemas.analysis import BreakdownItem, ManipulationScope


# Stage 5 결과 (조작 범위 + 점수 근거 목록)
@dataclass
class ReportResult:
    manipulation_scope: ManipulationScope
    breakdown: list[BreakdownItem]


# 조작 범위 판정 기준 (등급 경계와 같음, 데모용 첫 기준. 실환경 사진으로 다시 정할 것)
# 1. 점수 ≥ 80 → 실사 유력 / 점수 < 30 → AI 전면 생성
# 2. 그 사이(30~79): Stage 2 가 JPEG 잔차가 좁은 곳에 몰렸다고 판정(DETAIL_ELA_LOCAL)했으면 → 부분 편집 의심
#    아니면 55 이상 → 실사 유력, 미만 → AI 전면 생성
# 3. 80 이상에서는 ELA 만으로 부분 편집이라고 하지 않음 → ELA 기준이 아직 임시값이라 실사 사진에 잘못 붙는 것 방지
SCOPE_AUTHENTIC_MIN = 80
SCOPE_GLOBAL_MAX = 30
SCOPE_MIDDLE_SPLIT = 55

# dl 방식 내역서에서 점수에 안 더한 줄(FFT·ELA)의 문구 뒤에 붙임
NOTE_FFT_REFERENCE = " (참고, 점수 미반영)"
NOTE_ELA_REFERENCE = " (참고, 조작 범위 판정에 사용)"
# 메타 분류기가 점수를 낸 내역서에서 FFT·ELA 줄 문구 뒤에 붙임 (그 줄의 delta = 분류기 보정 중 그 단계 몫)
NOTE_CLASSIFIER = " (메타 분류기 보정)"
# 분류기 보정 줄에서 "판정하지 않음"·"참고용" 처럼 점수에 안 쓴다는 문구를 바꿈 → 문구와 점수가 어긋나지 않게
CLASSIFIER_FFT_DETAIL = "고주파 비율·스펙트럼 기울기를 딥러닝 결과와 함께 봄"


# breakdown 만들기 (항목 순서·이름은 API 계약 예시와 동일하게 유지)
# 1. dl 방식(ensemble.dl_score 있음): 합계가 최종 점수와 같게 만듦
#    → 딥러닝 줄 = 딥러닝 점수 − 100, EXIF 줄 = 실제로 더한 값, FFT·ELA 줄 = 0 + "참고" 문구
#    → 화면의 "기준 100 + 항목별 가감 = 최종 점수" 가 맞음
#    → 메타 분류기가 점수를 냈으면(ensemble.classifier_used) FFT·ELA 줄 = 분류기 보정 몫 + "메타 분류기 보정" 문구
#      → 딥러닝 점수 + EXIF + FFT + ELA = 최종 점수 (2단계 FFT·ELA 가 점수에 얼마나 들어갔는지 보임)
# 2. ensemble 이 없거나 dl_score 가 없는 예전 형식: 각 단계가 정한 설명용 점수 그대로 (합계는 최종 점수와 다를 수 있음)
def build_breakdown(
    model: ModelResult,
    forensics: ForensicsResult,
    meta: MetadataResult,
    ensemble: EnsembleResult | None = None,
) -> list[BreakdownItem]:
    if ensemble is not None and ensemble.dl_score is not None and ensemble.classifier_used:
        return [
            BreakdownItem(factor="딥러닝 시각 패턴 분석", delta=ensemble.dl_score - 100, detail=model.dl_detail),
            BreakdownItem(factor="FFT 고주파 스펙트럼", delta=ensemble.fft_adjust, detail=_classifier_fft_detail(forensics) + NOTE_CLASSIFIER),
            BreakdownItem(factor="ELA 압축 잔차", delta=ensemble.ela_adjust, detail=_classifier_ela_detail(forensics) + NOTE_CLASSIFIER),
            BreakdownItem(factor="EXIF 메타데이터", delta=ensemble.meta_applied, detail=_meta_detail(meta, ensemble)),
        ]
    if ensemble is not None and ensemble.dl_score is not None:
        return [
            BreakdownItem(factor="딥러닝 시각 패턴 분석", delta=ensemble.dl_score - 100, detail=model.dl_detail),
            BreakdownItem(factor="FFT 고주파 스펙트럼", delta=0, detail=forensics.fft_detail + NOTE_FFT_REFERENCE),
            BreakdownItem(factor="ELA 압축 잔차", delta=0, detail=forensics.ela_detail + NOTE_ELA_REFERENCE),
            BreakdownItem(factor="EXIF 메타데이터", delta=ensemble.meta_applied, detail=_meta_detail(meta, ensemble)),
        ]
    return [
        BreakdownItem(factor="딥러닝 시각 패턴 분석", delta=model.dl_delta, detail=model.dl_detail),
        BreakdownItem(factor="FFT 고주파 스펙트럼", delta=forensics.fft_delta, detail=forensics.fft_detail),
        BreakdownItem(factor="ELA 압축 잔차", delta=forensics.ela_delta, detail=forensics.ela_detail),
        BreakdownItem(factor="EXIF 메타데이터", delta=meta.score_delta, detail=meta.detail),
    ]


# 분류기 보정 줄의 FFT 문구: "수치만 표시, 판정하지 않음" → 함께 봤다는 문구 (계산 불가 등 다른 문구는 그대로)
def _classifier_fft_detail(forensics: ForensicsResult) -> str:
    return CLASSIFIER_FFT_DETAIL if forensics.fft_detail == DETAIL_FFT_VALUES_ONLY else forensics.fft_detail


# 분류기 보정 줄의 ELA 문구: "…압축 잔차는 참고용" → "…압축 잔차를 딥러닝 결과와 함께 봄"
def _classifier_ela_detail(forensics: ForensicsResult) -> str:
    return forensics.ela_detail.replace("압축 잔차는 참고용", "압축 잔차를 딥러닝 결과와 함께 봄")


# EXIF 줄 문구: 점수가 0·100 에서 잘려 가감점이 덜 반영됐으면 그 사실을 붙임
# → "카메라 촬영 정보 확인 +0" 처럼 근거와 점수가 어긋나 보이지 않게
def _meta_detail(meta: MetadataResult, ensemble: EnsembleResult) -> str:
    if ensemble.meta_applied == meta.score_delta:
        return meta.detail
    return f"{meta.detail} (원래 {meta.score_delta:+d}점, 점수 범위 0~100 이라 {ensemble.meta_applied:+d}점만 반영)"


# 조작 범위 판정 (기준은 위 SCOPE_* 설명)
# 1. 부분 편집 신호는 Stage 2 의 판정(JPEG + 잔차 집중 + 좁은 면적)을 그대로 씀 → 기준이 stage2 한 곳에만 있음
def decide_scope(ensemble: EnsembleResult, model: ModelResult, forensics: ForensicsResult) -> ManipulationScope:
    score = ensemble.authenticity_score
    if score >= SCOPE_AUTHENTIC_MIN:
        return ManipulationScope.LIKELY_AUTHENTIC
    if score < SCOPE_GLOBAL_MAX:
        return ManipulationScope.GLOBAL_AI_GENERATED
    if forensics.ela_detail == DETAIL_ELA_LOCAL:
        return ManipulationScope.LOCAL_EDIT_SUSPECTED
    if score >= SCOPE_MIDDLE_SPLIT:
        return ManipulationScope.LIKELY_AUTHENTIC
    return ManipulationScope.GLOBAL_AI_GENERATED


# 조작 범위 판정 + 점수 근거 목록을 한 번에 만듦
def build_report(
    ensemble: EnsembleResult,
    model: ModelResult,
    forensics: ForensicsResult,
    meta: MetadataResult,
) -> ReportResult:
    return ReportResult(
        manipulation_scope=decide_scope(ensemble, model, forensics),
        breakdown=build_breakdown(model, forensics, meta, ensemble),
    )
