# Stage 4 — 최종 점수(0~100) + 4등급 계산 코드
# 1. 점수 방식 두 가지 (.env SCORE_MODE)
#    - dl (기본): 딥러닝 실사 확률 × 100 + Stage 1 메타데이터 가감점(AI 표시 -15, 카메라 EXIF +5)
#      → Stage 2(FFT·ELA)는 점수 대신 Stage 5 조작 범위 판정과 근거 표시에 씀
#      → 딥러닝 exp023 은 대부분 사진에서 확신이 커서 메타 분류기가 AUC 를 바꾸지 못함 (ml exp026, 이슈 #108)
#    - meta: Stage 1~3 수치를 메타 분류기(XGBoost 등)에 넣어 실사 확률을 구하고 0~100 점으로 바꿈
#      → 분류기 파일이 없거나 읽지 못하면 서버가 dl 방식으로 돌아감 (main.py)
#      → 분류기 파일에 gate [아래, 위] 가 있으면 dl_human_prob 가 그 구간 안일 때만 분류기 점수,
#        밖이면 dl 방식과 똑같이 계산 (딥러닝이 확신하는 사진은 그대로, 헷갈리는 사진만 FFT·ELA·메타데이터로 보정)
#      → 근거: 딥러닝 exp013 기준 ml exp024 (원본 해상도 FODB+Synthbuster 로 학습한 로지스틱, gate 0.3~0.8) 가
#        실환경·OpenFake 에서 dl 방식보다 AUC 가 오름(0.853→0.901, 0.767→0.783) (이슈 #101)
#      → 분류기 파일에 calibration {"x", "y"} 가 있으면 구간 안 분류기 확률을 np.interp(p, x, y) 로 바꾼 뒤 점수로 만듦
#        (세트 B 에서 분류기 확률 분위수 → dl 방식 점수 분위수 표. 등급 비율이 dl 방식과 크게 달라지지 않게, exp025 이슈 #102)
# 2. 점수 → 등급 변환(score_to_grade)은 API 계약으로 고정
# 3. 점수 방향 절대 반전 금지: 높을수록 실사, 낮을수록 AI
# 4. 분류기 파일은 ml/scripts/08_train_meta.py 또는 10_meta_experiment.py --save 가 만든 meta_xgb.joblib
#    (backend/models/, Git 에는 안 올림)
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas.analysis import Grade

# 메타 분류기 입력 순서 (학습 코드와 반드시 같아야 함. 다르면 점수가 엉뚱하게 나옴)
# 08_train_meta.py 가 이 튜플을 그대로 import 해서 학습하고, 파일에 같이 저장함 → 불러올 때 비교
FEATURE_ORDER: tuple[str, ...] = (
    "dl_human_prob",
    "fft_hf_ratio",
    "fft_slope",
    "ela_mean",
    "ela_std",
    "ela_top5_concentration",
    "meta_status_code",
)

# 실사 클래스 번호 (ml/common.py LABEL_REAL 과 같음)
LABEL_REAL = 1

# 메타 분류기 파일의 model_format 값: model 칸이 XGBoost 자체 형식(UBJSON) 바이트라는 뜻 (08_train_meta.py 가 저장)
XGB_UBJ = "xgboost-ubj"


SCORE_MODE_DL = "dl"
SCORE_MODE_META = "meta"


# Stage 4 결과 (최종 점수 + 등급)
@dataclass
class EnsembleResult:
    authenticity_score: int  # 0~100
    grade: Grade
    # 딥러닝 점수(0~100)와 메타데이터 가감점 → Stage 5 내역서 합계를 최종 점수와 맞춤
    # 1. dl 방식: 실제로 더해진 값
    # 2. 분류기 방식: 딥러닝 점수 + 규칙 가감점(dl 방식과 같은 값) + 분류기 보정(fft_adjust + ela_adjust) = 최종 점수
    #    → 분류기가 dl 방식에서 바꾼 만큼을 FFT·ELA 줄에 나눠 보여줌 (classifier_used=True)
    dl_score: int | None = None
    meta_applied: int = 0
    fft_adjust: int = 0
    ela_adjust: int = 0
    classifier_used: bool = False


# 불러온 분류기 + 실사 확률이 들어 있는 predict_proba 열 번호
@dataclass
class MetaClassifier:
    model: Any
    real_index: int
    info: dict[str, Any]
    gate: tuple[float, float] | None = None  # dl_human_prob 가 이 구간 안일 때만 분류기 사용 (None = 항상)
    calibration: tuple[np.ndarray, np.ndarray] | None = None  # 분류기 확률 보정표 (x, y). None = 보정 안 함
    detector: list[float] | None = None  # 학습 때 쓴 딥러닝 모델 지문 (stage3_model.fingerprint). None = 기록 없음


# 점수 → 4등급 (80 / 55 / 30 경계)
def score_to_grade(score: int) -> Grade:
    if score >= 80:
        return Grade.SAFE_LIKELY_REAL
    if score >= 55:
        return Grade.CAUTION_EDITED_OR_RECOMPRESSED
    if score >= 30:
        return Grade.WARNING_AI_SUSPECTED
    return Grade.DANGER_HIGHLY_LIKELY_AI


# 메타 분류기 불러오기 (서버 시작 때 한 번)
# 1. 파일 형식: {"model": 분류기, "features": 피처 이름 목록, "info": 학습 정보} (08_train_meta.py 가 저장)
# 2. 파일이 없으면 FileNotFoundError, 형식·피처 순서가 다르면 ValueError → main.py 가 잡아서 경고 로그를 남기고 dl 방식으로 시작
# 3. predict_proba 의 어느 열이 "실사(1)" 인지 classes_ 로 찾아 둠 → 라벨 순서가 바뀌어도 점수 방향이 뒤집히지 않음
# 4. XGBoost 는 "model_format": "xgboost-ubj" 로 XGBoost 자체 형식(바이트)을 저장 → 여기서 XGBClassifier 로 되살림
#    → XGBoost 를 pickle 로 저장하면 OS 가 다를 때(Linux 학습 → Windows 서버) 못 읽음 (난수 상태 저장 형식 차이)
#    → 예전 파일(model 에 분류기 객체를 그대로 넣은 것)도 같은 OS 면 그대로 읽힘
# 5. 파일을 못 읽으면(손상·다른 OS 의 pickle, 패키지 없음) ValueError → main.py 가 잡아서 경고 로그를 남기고 dl 방식으로 시작
# 6. "gate": [아래, 위] 가 있으면 0 ≤ 아래 < 위 ≤ 1 인지 확인 → 아니면 ValueError (없으면 예전처럼 항상 분류기)
# 7. "calibration": {"x": [...], "y": [...]} 가 있으면 길이 같음(2 이상)·유한·x 증가·y 0~1 확인 → 아니면 ValueError
# 8. "detector": 학습 때 딥러닝 모델 지문(숫자 목록) → main.py 가 지금 모델 지문과 비교
def load_meta_classifier(path: Path) -> MetaClassifier:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"메타 분류기 파일이 없습니다: {path}")

    import joblib

    try:
        bundle = joblib.load(path)
    except Exception as e:
        raise ValueError(
            f"메타 분류기 파일을 읽지 못했습니다 ({type(e).__name__}: {e}). "
            "다른 OS 에서 저장한 XGBoost pickle 이면 최신 08_train_meta.py 로 다시 저장하세요."
        ) from e
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError("메타 분류기 형식이 다릅니다 ({model, features, info} 필요). 08_train_meta.py 로 다시 만드세요.")

    features = tuple(bundle["features"])
    if features != FEATURE_ORDER:
        raise ValueError(f"메타 분류기 피처 순서가 다릅니다. 파일: {features} / 서버: {FEATURE_ORDER}")

    model = bundle["model"]
    if bundle.get("model_format") == XGB_UBJ:
        from xgboost import XGBClassifier

        clf = XGBClassifier()
        try:
            clf.load_model(bytearray(model))
        except Exception as e:
            raise ValueError(f"메타 분류기(XGBoost) 모델을 읽지 못했습니다: {e}") from e
        model = clf
    if not hasattr(model, "predict_proba"):
        raise ValueError("메타 분류기에 predict_proba 가 없습니다.")
    classes = [int(c) for c in getattr(model, "classes_", [0, 1])]
    if LABEL_REAL not in classes:
        raise ValueError(f"메타 분류기 클래스에 실사({LABEL_REAL})가 없습니다: {classes}")

    return MetaClassifier(model=model, real_index=classes.index(LABEL_REAL), info=dict(bundle.get("info") or {}),
                          gate=_read_gate(bundle.get("gate")),
                          calibration=_read_calibration(bundle.get("calibration")),
                          detector=_read_detector(bundle.get("detector")))


# 분류기 파일의 gate 값 확인 → (아래, 위) 또는 None
def _read_gate(raw: Any) -> tuple[float, float] | None:
    if raw is None:
        return None
    try:
        low, high = (float(v) for v in raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"메타 분류기 gate 형식이 다릅니다 ([아래, 위] 필요): {raw!r}") from e
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 <= low < high <= 1.0):
        raise ValueError(f"메타 분류기 gate 범위가 이상합니다 (0 ≤ 아래 < 위 ≤ 1): {raw!r}")
    return low, high


# 분류기 파일의 calibration 값 확인 → (x, y) 또는 None
def _read_calibration(raw: Any) -> tuple[np.ndarray, np.ndarray] | None:
    if raw is None:
        return None
    try:
        x = np.asarray(raw["x"], dtype=np.float64)
        y = np.asarray(raw["y"], dtype=np.float64)
    except (TypeError, KeyError, ValueError) as e:
        raise ValueError(f"메타 분류기 calibration 형식이 다릅니다 ({{x, y}} 필요): {e}") from e
    ok = (x.ndim == 1 and x.shape == y.shape and len(x) >= 2
          and np.isfinite(x).all() and np.isfinite(y).all()
          and bool(np.all(np.diff(x) >= 0)) and y.min() >= 0.0 and y.max() <= 1.0)
    if not ok:
        raise ValueError("메타 분류기 calibration 값이 이상합니다 (길이 같음·2 이상, 유한, x 증가, y 0~1)")
    return x, y


# 분류기 파일의 detector(딥러닝 모델 지문) 확인 → 숫자 목록 또는 None
def _read_detector(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    try:
        values = [float(v) for v in raw]
    except (TypeError, ValueError) as e:
        raise ValueError(f"메타 분류기 detector 형식이 다릅니다 (숫자 목록 필요): {raw!r}") from e
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError(f"메타 분류기 detector 값이 이상합니다: {raw!r}")
    return values


# dl_human_prob 가 gate 구간 밖인지 (gate 가 없으면 항상 False → 분류기 사용)
def _outside_gate(gate: tuple[float, float] | None, dl_human_prob: float) -> bool:
    return gate is not None and not (gate[0] <= float(dl_human_prob) <= gate[1])


# 확률(0~1) → 점수(0~100). NaN 이면 0.5, 범위 밖이면 자름
def prob_to_score(p: float) -> int:
    p = float(p)
    if not math.isfinite(p):
        p = 0.5
    return int(round(min(1.0, max(0.0, p)) * 100))


# 점수 계산
# 1. features dict 를 FEATURE_ORDER 순서로 (1, 7) 배열로 만듦. 빠진 이름이 있으면 KeyError (코드 실수)
# 2. Stage 1~3 은 실패해도 유한한 중립값을 넣으므로, 여기서 NaN·무한대가 오면 ValueError
# 3. classifier 가 None 이면 dl 방식: 딥러닝 점수 + meta_delta(Stage 1 가감점) → 0~100 으로 자름
# 4. classifier 가 있으면 meta 방식: predict_proba 의 실사 열 → 0~1 로 자름 → ×100 반올림 (meta_delta 안 씀, 피처에 이미 있음)
#    → 내역서용으로 dl 방식 점수(딥러닝 + 규칙 가감점)와의 차이를 FFT·ELA 몫으로 나눔 (_split_adjust)
# 5. classifier.gate 가 있고 dl_human_prob 가 그 구간 밖이면 3번(dl 방식)과 똑같이 계산 → 내역서도 dl 방식 그대로
# 6. classifier.calibration 이 있으면 4번 확률을 np.interp 로 바꾼 뒤 점수로 만듦
def compute_score(features: dict[str, float], classifier: MetaClassifier | None, meta_delta: int = 0) -> EnsembleResult:
    values = [float(features[k]) for k in FEATURE_ORDER]
    bad = [k for k, v in zip(FEATURE_ORDER, values) if not math.isfinite(v)]
    if bad:
        raise ValueError(f"Stage 4 입력 값이 숫자가 아닙니다: {bad}")

    dl = prob_to_score(features["dl_human_prob"])
    dl_way = min(100, max(0, dl + int(meta_delta)))
    if classifier is None or _outside_gate(classifier.gate, features["dl_human_prob"]):
        return EnsembleResult(authenticity_score=dl_way, grade=score_to_grade(dl_way), dl_score=dl, meta_applied=dl_way - dl)

    x = np.array([values], dtype=np.float32)
    p_real = float(classifier.model.predict_proba(x)[0, classifier.real_index])
    if not math.isfinite(p_real):
        p_real = 0.5
    p_real = min(1.0, max(0.0, p_real))
    if classifier.calibration is not None:
        p_real = float(np.interp(p_real, *classifier.calibration))
    score = int(round(p_real * 100))
    fft_adjust = int(round((score - dl_way) * _fft_share(classifier.model, values)))
    return EnsembleResult(
        authenticity_score=score, grade=score_to_grade(score), dl_score=dl, meta_applied=dl_way - dl,
        fft_adjust=fft_adjust, ela_adjust=score - dl_way - fft_adjust, classifier_used=True,
    )


# 분류기 보정(최종 점수 − dl 방식 점수) 중 FFT 몫의 비율 (나머지는 ELA)
# 1. 표준화 + 로지스틱 회귀 파이프라인이면: 이 사진에서 FFT 피처 2개·ELA 피처 3개가 로짓에 기여한 크기(|계수 × 표준화 값|) 비율
# 2. 그 밖의 모델(XGBoost 등)은 기여도를 바로 못 구하므로 반반
# 3. 설명용 나눔. 합계(FFT 몫 + ELA 몫 = 보정)는 항상 맞음
# 4. 근사임: 보정에는 분류기가 dl_human_prob·meta_status_code 를 dl 방식과 다르게 쓴 영향도 섞여 있는데,
#    내역서 딥러닝 줄(실사 확률 × 100)·EXIF 줄(규칙 가감점)은 dl 방식 값 그대로 두므로 그 몫까지 FFT·ELA 줄에 보임
#    (SCORE_MODE=meta 일 때만 해당, 기본 dl 은 FFT·ELA 줄이 0점 참고 줄)
_FFT_IDX = (FEATURE_ORDER.index("fft_hf_ratio"), FEATURE_ORDER.index("fft_slope"))
_ELA_IDX = (FEATURE_ORDER.index("ela_mean"), FEATURE_ORDER.index("ela_std"), FEATURE_ORDER.index("ela_top5_concentration"))


def _fft_share(model: Any, values: list[float]) -> float:
    try:
        scaler, linear = model.steps[0][1], model.steps[-1][1]
        z = (np.asarray(values, dtype=np.float64) - scaler.mean_) / scaler.scale_
        c = np.abs(np.asarray(linear.coef_, dtype=np.float64).ravel() * z)
        fft, ela = float(c[list(_FFT_IDX)].sum()), float(c[list(_ELA_IDX)].sum())
    except (AttributeError, IndexError, TypeError, ValueError):
        return 0.5
    total = fft + ela
    return fft / total if math.isfinite(total) and total > 0 else 0.5
