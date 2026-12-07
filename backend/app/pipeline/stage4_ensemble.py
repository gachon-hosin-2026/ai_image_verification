# Stage 4 — 최종 점수(0~100) + 4등급 계산 코드
# 1. 점수 방식 두 가지 (.env SCORE_MODE)
#    - dl (기본): 딥러닝 실사 확률 × 100 + Stage 1 메타데이터 가감점(AI 표시 -15, 카메라 EXIF +5)
#      → 메타 분류기가 딥러닝만 쓴 것과 성능 차이 ±0.5%p 이내라서 (meta_exp013), 검증된 딥러닝 점수를 기본으로
#      → Stage 2(FFT·ELA)는 점수 대신 Stage 5 조작 범위 판정과 근거 표시에 씀
#    - meta: Stage 1~3 수치를 메타 분류기(XGBoost 등)에 넣어 실사 확률을 구하고 0~100 점으로 바꿈
# 2. 점수 → 등급 변환(score_to_grade)은 API 계약으로 고정
# 3. ⚠️ 점수 방향 절대 반전 금지: 높을수록 실사, 낮을수록 AI
# 4. 분류기 파일은 ml/scripts/08_train_meta.py 가 만든 meta_xgb.joblib (backend/models/, Git 에는 안 올림)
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
    # dl 방식일 때만: 딥러닝 점수(0~100)와 실제로 더해진 메타데이터 가감점 → Stage 5 내역서 합계를 최종 점수와 맞춤
    dl_score: int | None = None
    meta_applied: int = 0


# 불러온 분류기 + 실사 확률이 들어 있는 predict_proba 열 번호
@dataclass
class MetaClassifier:
    model: Any
    real_index: int
    info: dict[str, Any]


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
# 2. 파일이 없으면 FileNotFoundError, 형식·피처 순서가 다르면 ValueError → main.py 가 잡아서 서버는 켜고 분석만 503
# 3. predict_proba 의 어느 열이 "실사(1)" 인지 classes_ 로 찾아 둠 → 라벨 순서가 바뀌어도 점수 방향이 뒤집히지 않음
# 4. XGBoost 는 "model_format": "xgboost-ubj" 로 XGBoost 자체 형식(바이트)을 저장 → 여기서 XGBClassifier 로 되살림
#    → XGBoost 를 pickle 로 저장하면 OS 가 다를 때(Linux 학습 → Windows 서버) 못 읽음 (난수 상태 저장 형식 차이)
#    → 예전 파일(model 에 분류기 객체를 그대로 넣은 것)도 같은 OS 면 그대로 읽힘
# 5. 파일을 못 읽으면(손상·다른 OS 의 pickle·패키지 없음) ValueError → 서버는 켜지고 분석만 503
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

    return MetaClassifier(model=model, real_index=classes.index(LABEL_REAL), info=dict(bundle.get("info") or {}))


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
def compute_score(features: dict[str, float], classifier: MetaClassifier | None, meta_delta: int = 0) -> EnsembleResult:
    values = [float(features[k]) for k in FEATURE_ORDER]
    bad = [k for k, v in zip(FEATURE_ORDER, values) if not math.isfinite(v)]
    if bad:
        raise ValueError(f"Stage 4 입력 값이 숫자가 아닙니다: {bad}")

    if classifier is None:
        dl = prob_to_score(features["dl_human_prob"])
        score = min(100, max(0, dl + int(meta_delta)))
        return EnsembleResult(authenticity_score=score, grade=score_to_grade(score), dl_score=dl, meta_applied=score - dl)

    x = np.array([values], dtype=np.float32)
    p_real = float(classifier.model.predict_proba(x)[0, classifier.real_index])
    if not math.isfinite(p_real):
        p_real = 0.5
    p_real = min(1.0, max(0.0, p_real))
    score = int(round(p_real * 100))
    return EnsembleResult(authenticity_score=score, grade=score_to_grade(score))
