# Stage 5 조작 범위 판정 + 내역서(breakdown) 테스트
# 1. 점수 구간 + Stage 2 부분 편집 판정으로 범위가 정해지는지
# 2. dl 방식 내역서 합계(100 + 가감점)가 최종 점수와 같은지
# 3. 실제 모드 전체 흐름: 가짜 ONNX 모델로 _run_production 이 끝까지 도는지 (메타 분류기 파일 없이)
from pathlib import Path

import pytest

from app.pipeline import orchestrator
from app.pipeline import stage4_ensemble as s4
from app.pipeline import stage5_report as s5
from app.pipeline.orchestrator import LoadedModels
from app.pipeline.stage0_preprocess import preprocess_bytes
from app.pipeline.stage1_metadata import MetadataResult
from app.pipeline.stage2_forensics import DETAIL_ELA_LOCAL, DETAIL_ELA_UNIFORM, ForensicsResult
from app.pipeline.stage3_model import ModelResult
from app.schemas.analysis import ManipulationScope as S
from tests.test_mock_stage3 import _jpeg, _paths, fake_model, session  # noqa: F401 (가짜 ONNX 모델 픽스처)

FEATURES = {
    "dl_human_prob": 0.9, "fft_hf_ratio": 0.14, "fft_slope": -1.85, "ela_mean": 4.2,
    "ela_std": 18.4, "ela_top5_concentration": 0.22, "meta_status_code": 0.0,
}


# Stage 2 결과 (local=True 면 ELA 가 부분 수정 의심)
def _forensics(local: bool) -> ForensicsResult:
    return ForensicsResult(
        fft_hf_ratio=0.14, fft_slope=-1.85, ela_mean=4.2, ela_std=18.4, ela_top5_concentration=0.6 if local else 0.1,
        fft_delta=0, fft_detail="FFT 문구", ela_delta=-10 if local else 0,
        ela_detail=DETAIL_ELA_LOCAL if local else DETAIL_ELA_UNIFORM, ela_image_path=Path("ela.png"),
    )


# Stage 3 결과 (실사 확률 p)
def _model(p: float) -> ModelResult:
    return ModelResult(dl_human_prob=p, dl_delta=0, dl_detail="딥러닝 문구", gradcam_image_path=Path("g.png"))


# Stage 4 결과 (점수만 지정)
def _ensemble(score: int) -> s4.EnsembleResult:
    return s4.EnsembleResult(authenticity_score=score, grade=s4.score_to_grade(score))


# 점수·ELA 결과별 조작 범위 판정
@pytest.mark.parametrize("score,local,scope", [
    (95, False, S.LIKELY_AUTHENTIC),
    (85, True, S.LIKELY_AUTHENTIC),        # 80 이상은 ELA 만으로 부분 편집이라 하지 않음
    (70, False, S.LIKELY_AUTHENTIC),
    (70, True, S.LOCAL_EDIT_SUSPECTED),
    (40, True, S.LOCAL_EDIT_SUSPECTED),
    (40, False, S.GLOBAL_AI_GENERATED),
    (20, True, S.GLOBAL_AI_GENERATED),     # 30 미만은 전면 생성
    (0, False, S.GLOBAL_AI_GENERATED),
])
def test_decide_scope(score, local, scope):
    assert s5.decide_scope(_ensemble(score), _model(score / 100), _forensics(local)) == scope


# dl 모드: 100 + 근거 가감점 합 = 최종 점수
@pytest.mark.parametrize("p,meta_delta", [(0.9, 0), (0.62, -15), (0.97, 5), (0.03, -15)])
def test_dl_breakdown_sums_to_score(p, meta_delta):
    ens = s4.compute_score({**FEATURES, "dl_human_prob": p}, None, meta_delta=meta_delta)
    meta = MetadataResult(score_delta=meta_delta, detail="메타 문구")
    rows = s5.build_breakdown(_model(p), _forensics(True), meta, ens)
    assert [r.factor for r in rows] == ["딥러닝 시각 패턴 분석", "FFT 고주파 스펙트럼", "ELA 압축 잔차", "EXIF 메타데이터"]
    assert 100 + sum(r.delta for r in rows) == ens.authenticity_score
    assert rows[1].delta == 0 and rows[1].detail.endswith(s5.NOTE_FFT_REFERENCE)
    assert rows[2].delta == 0 and rows[2].detail.startswith(DETAIL_ELA_LOCAL)
    clipped = ens.meta_applied != meta_delta
    assert ("점만 반영" in rows[3].detail) == clipped


# meta 모드: 각 단계 가감점을 그대로 보여줌 (FFT 는 판정하지 않아 0, 이슈 #71 → ELA −10·EXIF +5 로 전달 확인)
def test_meta_breakdown_keeps_stage_deltas():
    rows = s5.build_breakdown(_model(0.9), _forensics(True), MetadataResult(score_delta=5, detail="x"), _ensemble(90))
    assert [r.delta for r in rows] == [0, 0, -10, 5]


# 메타 분류기가 점수를 냄: 딥러닝 점수 + FFT 몫 + ELA 몫 + EXIF = 최종 점수, FFT·ELA 문구 끝에 "(메타 분류기 보정)"
def test_classifier_breakdown_sums_to_score():
    ens = s4.EnsembleResult(authenticity_score=42, grade=s4.score_to_grade(42), dl_score=55, meta_applied=5,
                            fft_adjust=-7, ela_adjust=-11, classifier_used=True)
    rows = s5.build_breakdown(_model(0.55), _forensics(False), MetadataResult(score_delta=5, detail="x"), ens)
    assert [r.delta for r in rows] == [-45, -7, -11, 5]
    assert 100 + sum(r.delta for r in rows) == 42
    assert rows[1].detail.endswith(s5.NOTE_CLASSIFIER) and rows[2].detail.endswith(s5.NOTE_CLASSIFIER)


# ── 실제 모드 전체 흐름 (가짜 ONNX 모델, 메타 분류기 없음) ──────────

# 실제 모드 전체 흐름 (가짜 모델로 Stage 0~5)
def test_production_dl_mode_end_to_end(tmp_path, session):
    models = LoadedModels(onnx_session=session)
    assert models.ready  # dl 방식은 메타 분류기 없이 준비됨
    assert not LoadedModels(onnx_session=session, score_mode=s4.SCORE_MODE_META).ready

    r = orchestrator._run_production(preprocess_bytes(_jpeg()), "prod", models, _paths(tmp_path, "prod"))
    assert 0 <= r.authenticity_score <= 100
    assert 100 + sum(b.delta for b in r.breakdown) == r.authenticity_score
    assert r.authenticity_score == s4.prob_to_score(r.metrics.dl_human_prob) + r.breakdown[3].delta
    assert r.grade == s4.score_to_grade(r.authenticity_score)
    assert r.manipulation_scope in set(S)


# 한글 경로에도 이미지 저장 (Windows 에서 cv2.imwrite 는 실패함 → stage3_model.imwrite 사용)
def test_imwrite_korean_path(tmp_path):
    import cv2
    import numpy as np

    from app.pipeline.stage3_model import imwrite

    out = tmp_path / "학교생활" / "히트맵.png"
    out.parent.mkdir()
    img = np.full((8, 8, 3), 200, np.uint8)
    imwrite(out, img)
    back = cv2.imdecode(np.frombuffer(out.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert back.shape == (8, 8, 3) and int(back[0, 0, 0]) == 200


# 분류기 보정 줄은 "판정하지 않음"·"참고용" 문구를 쓰지 않음 (점수가 들어갔으므로)
def test_classifier_detail_not_reference():
    from app.pipeline.stage2_forensics import DETAIL_ELA_LOSSLESS, DETAIL_FFT_VALUES_ONLY

    f = ForensicsResult(
        fft_hf_ratio=0.14, fft_slope=-1.85, ela_mean=4.2, ela_std=18.4, ela_top5_concentration=0.1,
        fft_delta=0, fft_detail=DETAIL_FFT_VALUES_ONLY, ela_delta=0, ela_detail=DETAIL_ELA_LOSSLESS, ela_image_path=Path("ela.png"),
    )
    ens = s4.EnsembleResult(authenticity_score=40, grade=s4.score_to_grade(40), dl_score=45, fft_adjust=-2, ela_adjust=-3,
                            classifier_used=True)
    rows = s5.build_breakdown(_model(0.45), f, MetadataResult(score_delta=0, detail="x"), ens)
    assert rows[1].detail == s5.CLASSIFIER_FFT_DETAIL + s5.NOTE_CLASSIFIER
    assert "참고" not in rows[2].detail and rows[2].detail.endswith(s5.NOTE_CLASSIFIER)
