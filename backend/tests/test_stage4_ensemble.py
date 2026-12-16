# Stage 4 메타 분류기 불러오기·점수 계산 테스트
# 1. 진짜 분류기 대신 가짜 분류기(dl_human_prob 를 그대로 실사 확률로 냄)와 작은 XGBoost 를 씀
# 2. 실행: backend 폴더에서 python -m pytest tests/test_stage4_ensemble.py -q
import math

import joblib
import numpy as np
import pytest

from app.pipeline import stage4_ensemble as s4
from app.schemas.analysis import Grade

FEATURES = {
    "dl_human_prob": 0.9,
    "fft_hf_ratio": 0.14,
    "fft_slope": -1.85,
    "ela_mean": 4.2,
    "ela_std": 18.4,
    "ela_top5_concentration": 0.22,
    "meta_status_code": 0.0,
}


# 가짜 분류기: 실사 확률 = 첫 번째 피처(dl_human_prob)
# classes 순서를 바꿔서 "실사 열" 을 classes_ 로 찾는지 확인
class FakeModel:
    # classes 순서를 바꿔서 실사 클래스 위치를 찾는지 확인할 수 있게 함
    def __init__(self, classes=(0, 1)):
        self.classes_ = np.array(classes)

    # 실사 확률 p 를 classes 순서에 맞게 돌려줌
    def predict_proba(self, x):
        p = np.asarray(x, dtype=np.float64)[:, 0]
        cols = {1: p, 0: 1 - p}
        return np.stack([cols[int(c)] for c in self.classes_], axis=1)


# 메타 분류기 파일 묶음 저장
def _save(tmp_path, model, features=s4.FEATURE_ORDER, name="meta_xgb.joblib"):
    path = tmp_path / name
    joblib.dump({"model": model, "features": list(features), "info": {"name": "test"}}, path)
    return path


# ── 불러오기 ──────────────────────────────────────────

# 파일이 없으면 FileNotFoundError
def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        s4.load_meta_classifier(tmp_path / "none.joblib")


# 묶음 형식이 아닌 모델만 저장한 파일은 거부
def test_load_rejects_bare_model(tmp_path):
    path = tmp_path / "bare.joblib"
    joblib.dump(FakeModel(), path)
    with pytest.raises(ValueError):
        s4.load_meta_classifier(path)


# 피처 순서가 다르면 거부
def test_load_rejects_feature_order_mismatch(tmp_path):
    swapped = list(s4.FEATURE_ORDER)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError, match="순서"):
        s4.load_meta_classifier(_save(tmp_path, FakeModel(), swapped))


# 실사 클래스가 없는 모델은 거부
def test_load_rejects_model_without_real_class(tmp_path):
    with pytest.raises(ValueError, match="실사"):
        s4.load_meta_classifier(_save(tmp_path, FakeModel(classes=(0, 2))))


# 정상 파일은 불러짐
def test_load_ok(tmp_path):
    clf = s4.load_meta_classifier(_save(tmp_path, FakeModel()))
    assert clf.real_index == 1 and clf.info["name"] == "test"


# ── 점수 계산 ──────────────────────────────────────────

# 점수 방향: 실사 확률이 높을수록 점수가 높음 (클래스 순서와 상관없이)
@pytest.mark.parametrize("classes", [(0, 1), (1, 0)])
@pytest.mark.parametrize("p, score, grade", [
    (0.9, 90, Grade.SAFE_LIKELY_REAL),
    (0.6, 60, Grade.CAUTION_EDITED_OR_RECOMPRESSED),
    (0.3, 30, Grade.WARNING_AI_SUSPECTED),
    (0.1, 10, Grade.DANGER_HIGHLY_LIKELY_AI),
])
def test_score_direction(tmp_path, classes, p, score, grade):
    # 높을수록 실사: 실사 확률 p → 점수 p×100 (classes_ 순서와 상관없이)
    clf = s4.load_meta_classifier(_save(tmp_path, FakeModel(classes)))
    r = s4.compute_score({**FEATURES, "dl_human_prob": p}, clf)
    assert r.authenticity_score == score and r.grade == grade


# 점수는 0~100 으로 잘림
@pytest.mark.parametrize("p, score", [(1.7, 100), (-0.4, 0)])
def test_score_clipped(tmp_path, p, score):
    clf = s4.load_meta_classifier(_save(tmp_path, FakeModel()))
    assert s4.compute_score({**FEATURES, "dl_human_prob": p}, clf).authenticity_score == score


# 피처가 빠지면 오류
def test_missing_feature_raises(tmp_path):
    clf = s4.load_meta_classifier(_save(tmp_path, FakeModel()))
    with pytest.raises(KeyError):
        s4.compute_score({k: v for k, v in FEATURES.items() if k != "ela_std"}, clf)


# NaN·무한대 피처면 오류
@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_feature_raises(tmp_path, bad):
    clf = s4.load_meta_classifier(_save(tmp_path, FakeModel()))
    with pytest.raises(ValueError):
        s4.compute_score({**FEATURES, "ela_mean": bad}, clf)


# 필요 없는 피처는 무시
def test_extra_features_ignored(tmp_path):
    clf = s4.load_meta_classifier(_save(tmp_path, FakeModel()))
    assert s4.compute_score({**FEATURES, "unused": 1.0}, clf).authenticity_score == 90


# ── 진짜 XGBoost ──────────────

# 작은 XGBoost 분류기 (첫 피처가 클수록 실사로 학습)
def _xgb_model():
    xgb = pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, len(s4.FEATURE_ORDER))).astype(np.float32)
    y = (x[:, 0] > 0).astype(int)  # 첫 피처가 클수록 실사
    return xgb.XGBClassifier(n_estimators=20, max_depth=2).fit(x, y), x


# dl_human_prob 가 높을수록 점수가 높은지 확인
def _assert_direction(clf):
    high = s4.compute_score({**FEATURES, "dl_human_prob": 2.0}, clf).authenticity_score
    low = s4.compute_score({**FEATURES, "dl_human_prob": -2.0}, clf).authenticity_score
    assert 0 <= low < 50 < high <= 100


# 예전 형식: 분류기 객체를 그대로 pickle (같은 OS 에서는 읽힘)
def test_xgboost_pickled_object(tmp_path):
    model, _ = _xgb_model()
    _assert_direction(s4.load_meta_classifier(_save(tmp_path, model)))


# 08_train_meta.py 가 저장하는 형식: XGBoost 자체 형식 바이트 → 다른 OS 에서도 읽힘, 예측값도 원래와 같음
def test_xgboost_ubj_bundle(tmp_path):
    model, x = _xgb_model()
    path = tmp_path / "meta_xgb.joblib"
    joblib.dump({"model": bytes(model.get_booster().save_raw("ubj")), "model_format": s4.XGB_UBJ,
                 "features": list(s4.FEATURE_ORDER), "info": {"name": "test"}}, path)
    clf = s4.load_meta_classifier(path)
    assert clf.real_index == 1
    np.testing.assert_allclose(clf.model.predict_proba(x), model.predict_proba(x), rtol=1e-6)
    _assert_direction(clf)


# 깨진 ubj 바이트 → 알아볼 수 있는 오류
def test_xgboost_ubj_broken_bytes(tmp_path):
    pytest.importorskip("xgboost")
    path = tmp_path / "meta_xgb.joblib"
    joblib.dump({"model": b"not a model", "model_format": s4.XGB_UBJ, "features": list(s4.FEATURE_ORDER)}, path)
    with pytest.raises(ValueError):
        s4.load_meta_classifier(path)


# 파일이 깨졌거나 다른 OS 의 pickle 이라 못 읽으면 ValueError (main.py 가 잡아서 서버는 켜짐)
def test_unreadable_file_raises_value_error(tmp_path):
    path = tmp_path / "meta_xgb.joblib"
    path.write_bytes(bytes([0x80, 0x04]) + b"broken pickle")
    with pytest.raises(ValueError, match="읽지 못했습니다"):
        s4.load_meta_classifier(path)


# ── dl 방식 (classifier=None): 딥러닝 점수 + 메타데이터 가감점 ──────────────

# dl 모드 점수 = 실사 확률 × 100 + 메타데이터 가감점 (0~100 으로 자름)
@pytest.mark.parametrize("p,delta,score,applied", [
    (0.9, 0, 90, 0),
    (0.9, -15, 75, -15),   # AI 표시 → 감점
    (0.98, 5, 100, 2),     # 100 에서 잘림 → 실제로 더한 값은 2
    (0.05, -15, 0, -5),    # 0 에서 잘림
    (0.424, 5, 47, 5),
])
def test_dl_mode_score(p, delta, score, applied):
    r = s4.compute_score({**FEATURES, "dl_human_prob": p}, None, meta_delta=delta)
    assert r.authenticity_score == score
    assert r.dl_score == s4.prob_to_score(p)
    assert r.meta_applied == applied
    assert r.dl_score + r.meta_applied == r.authenticity_score
    assert r.grade == s4.score_to_grade(score)


# dl 모드: 실사 확률이 NaN 이면 오류
def test_dl_mode_rejects_non_finite():
    with pytest.raises(ValueError):
        s4.compute_score({**FEATURES, "ela_mean": math.nan}, None)


# meta 모드: 메타데이터 가감점을 따로 더하지 않음 (분류기가 이미 반영)
# → 내역서용 값: 딥러닝 점수 + 규칙 가감점 + FFT 몫 + ELA 몫 = 최종 점수
def test_meta_mode_ignores_meta_delta(tmp_path):
    clf = s4.load_meta_classifier(_save(tmp_path, FakeModel()))
    r = s4.compute_score(FEATURES, clf, meta_delta=-15)
    assert r.authenticity_score == 90 and r.classifier_used
    assert r.dl_score == s4.prob_to_score(FEATURES["dl_human_prob"])
    assert r.dl_score + r.meta_applied + r.fft_adjust + r.ela_adjust == 90


# ── gate (구간 제한 meta 방식, 이슈 #101) ─────────────────────

# 가짜 분류기: 입력과 상관없이 실사 확률 0.2 → gate 안에서 분류기 점수가 쓰였는지 구분하기 쉬움
class ConstModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, x):
        n = len(x)
        return np.column_stack([np.full(n, 0.8), np.full(n, 0.2)])


def _save_gate(tmp_path, gate, model=None):
    path = tmp_path / "meta_xgb.joblib"
    joblib.dump({"model": model or ConstModel(), "features": list(s4.FEATURE_ORDER), "info": {}, "gate": gate}, path)
    return path


# gate 를 읽어 둠, 없으면 None (예전 파일은 항상 분류기)
def test_gate_loaded(tmp_path):
    assert s4.load_meta_classifier(_save_gate(tmp_path, [0.3, 0.8])).gate == (0.3, 0.8)
    assert s4.load_meta_classifier(_save(tmp_path, FakeModel())).gate is None


# gate 안: 분류기 점수 (meta_delta 안 씀) / 밖: dl 방식과 똑같이 (딥러닝 점수 + meta_delta)
# 둘 다 딥러닝 점수 + EXIF + FFT 몫 + ELA 몫 = 최종 점수 (밖이면 FFT·ELA 몫 0)
@pytest.mark.parametrize("p,delta,score,used", [
    (0.5, 5, 20, True),     # 안 → 분류기 0.2
    (0.3, -15, 20, True),   # 경계 포함
    (0.8, 5, 20, True),
    (0.9, 5, 95, False),    # 위 → dl 방식
    (0.1, -15, 0, False),   # 아래 → dl 방식 (0 에서 잘림)
])
def test_gate_switches_between_meta_and_dl(tmp_path, p, delta, score, used):
    clf = s4.load_meta_classifier(_save_gate(tmp_path, [0.3, 0.8]))
    r = s4.compute_score({**FEATURES, "dl_human_prob": p}, clf, meta_delta=delta)
    assert r.authenticity_score == score
    assert r.classifier_used == used
    assert r.dl_score == round(p * 100)
    assert r.dl_score + r.meta_applied + r.fft_adjust + r.ela_adjust == r.authenticity_score
    if not used:
        assert r.fft_adjust == r.ela_adjust == 0
    assert r.grade == s4.score_to_grade(score)


# gate 형식·범위가 이상하면 ValueError → main.py 가 잡아서 dl 방식으로 시작
@pytest.mark.parametrize("gate", [[0.8, 0.3], [0.3], "abc", [-0.1, 0.5], [0.2, 1.5], [math.nan, 0.5]])
def test_gate_invalid(tmp_path, gate):
    with pytest.raises(ValueError):
        s4.load_meta_classifier(_save_gate(tmp_path, gate))


# 로지스틱 회귀 파이프라인(10_meta_experiment.py --save 형식)도 그대로 불러와 점수 계산
def test_gate_with_sklearn_pipeline(tmp_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, len(s4.FEATURE_ORDER)))
    y = (x[:, 0] > 0).astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, y)
    clf = s4.load_meta_classifier(_save_gate(tmp_path, [0.3, 0.8], model))
    r = s4.compute_score({**FEATURES, "dl_human_prob": 0.5}, clf)
    expected = s4.prob_to_score(model.predict_proba(np.array([[FEATURES[k] if k != "dl_human_prob" else 0.5
                                                               for k in s4.FEATURE_ORDER]]))[0, 1])
    assert r.authenticity_score == expected and r.classifier_used


# 로지스틱 회귀면 분류기 보정을 FFT·ELA 기여 크기 비율로 나눔 → FFT 계수만 있는 모델이면 보정이 전부 FFT 줄로
def test_adjust_split_by_logreg_contribution(tmp_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, len(s4.FEATURE_ORDER)))
    y = (x[:, 1] > 0).astype(int)  # fft_hf_ratio 로만 갈림
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, y)
    model.steps[-1][1].coef_[:] = 0.0
    model.steps[-1][1].coef_[0, 1] = 3.0
    clf = s4.load_meta_classifier(_save_gate(tmp_path, [0.0, 1.0], model))
    r = s4.compute_score({**FEATURES, "dl_human_prob": 0.5, "fft_hf_ratio": 2.0}, clf)
    assert r.classifier_used and r.ela_adjust == 0
    assert r.fft_adjust == r.authenticity_score - r.dl_score - r.meta_applied != 0


# 로지스틱 회귀가 아닌 모델(XGBoost 등)은 반반으로 나눔
def test_adjust_split_half_for_other_models(tmp_path):
    clf = s4.load_meta_classifier(_save_gate(tmp_path, [0.3, 0.8]))
    r = s4.compute_score({**FEATURES, "dl_human_prob": 0.5}, clf)  # 50 → 20, 보정 −30
    assert (r.fft_adjust, r.ela_adjust) == (-15, -15)


def _save_calib(tmp_path, calib, gate=(0.3, 0.8)):
    path = tmp_path / "meta_xgb.joblib"
    joblib.dump({"model": ConstModel(), "features": list(s4.FEATURE_ORDER), "info": {},
                 "gate": list(gate), "calibration": calib}, path)
    return path


# calibration 이 있으면 구간 안 분류기 확률(0.2)을 표로 바꿔 점수로 (0.2 → 0.1 과 0.5 사이 → 0.4), 구간 밖은 dl 방식 그대로
def test_calibration_applied_inside_gate(tmp_path):
    clf = s4.load_meta_classifier(_save_calib(tmp_path, {"x": [0.0, 0.1, 0.3, 1.0], "y": [0.0, 0.3, 0.5, 1.0]}))
    assert s4.compute_score({**FEATURES, "dl_human_prob": 0.5}, clf).authenticity_score == 40
    r = s4.compute_score({**FEATURES, "dl_human_prob": 0.9}, clf, meta_delta=5)
    assert r.authenticity_score == 95 and r.dl_score == 90
    assert s4.load_meta_classifier(_save_gate(tmp_path, [0.3, 0.8])).calibration is None


# calibration 형식·값이 이상하면 ValueError
@pytest.mark.parametrize("calib", [
    {"x": [0.0, 1.0]},                          # y 없음
    {"x": [0.0, 1.0], "y": [0.0]},              # 길이 다름
    {"x": [0.5], "y": [0.5]},                   # 1개
    {"x": [1.0, 0.0], "y": [0.0, 1.0]},         # x 감소
    {"x": [0.0, 1.0], "y": [0.0, 1.5]},         # y 범위 밖
    {"x": [0.0, math.nan], "y": [0.0, 1.0]},    # NaN
    "abc",
])
def test_calibration_invalid(tmp_path, calib):
    with pytest.raises(ValueError):
        s4.load_meta_classifier(_save_calib(tmp_path, calib))


# detector(딥러닝 모델 지문) 형식이 이상하면 ValueError
@pytest.mark.parametrize("detector", ["abc", [], [math.nan], [None]])
def test_detector_invalid(tmp_path, detector):
    path = tmp_path / "meta_xgb.joblib"
    joblib.dump({"model": ConstModel(), "features": list(s4.FEATURE_ORDER), "info": {}, "gate": [0.3, 0.8],
                 "detector": detector}, path)
    with pytest.raises(ValueError):
        s4.load_meta_classifier(path)
