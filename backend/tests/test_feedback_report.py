# 설문 결과 집계 스크립트(scripts/feedback_report.py) 테스트
# 1. 점수 방식·분류기 사용 여부로 묶음을 나누는지
# 2. 실제 모드 + 실사/AI 답만 세고, 재압축·Mock·모름은 빼고, 같은 분석은 마지막 답만 쓰는지
import uuid
from collections import Counter

from app.db.database import SessionLocal, init_db
from app.db.models import Analysis, Feedback
from scripts import feedback_report as fr


def _breakdown(classifier: bool) -> list[dict]:
    tail = " (메타 분류기 보정)" if classifier else " (참고, 점수 미반영)"
    return [{"detail": "dl"}, {"detail": "fft" + tail}, {"detail": "ela" + tail}, {"detail": "exif"}]


def test_group_of():
    assert fr.group_of({"breakdown": _breakdown(False)}) == "dl"
    assert fr.group_of({"_pipeline": {"version": 1}, "breakdown": _breakdown(True)}) == "dl"
    assert fr.group_of({"_pipeline": {"score": "meta"}, "breakdown": _breakdown(True)}) == "meta·분류기"
    assert fr.group_of({"_pipeline": {"score": "meta"}, "breakdown": _breakdown(False)}) == "meta·dl 그대로"
    assert fr.group_of({}) == "dl"


def _add(db, mode="production", source="upload", grade="WARNING_AI_SUSPECTED", labels=("REAL",), classifier=True):
    aid = str(uuid.uuid4())
    db.add(Analysis(
        id=aid, mode=mode, source_type=source, mime="image/jpeg", width=1, height=1, sha256="x", phash="x",
        original_path="x", authenticity_score=40, grade=grade, manipulation_scope="GLOBAL_AI_GENERATED", latency_ms=1,
        result_json={"_pipeline": {"score": "meta"}, "breakdown": _breakdown(classifier)},
    ))
    db.flush()
    for label in labels:
        db.add(Feedback(analysis_id=aid, user_label=label))
    return aid


def test_load_rows_filters():
    init_db()
    before = Counter(fr.load_rows(None))  # 다른 테스트가 남긴 기록은 지우지 않고 차이만 봄
    with SessionLocal() as db:
        _add(db)                                            # 셈: meta·분류기, REAL, 경고
        _add(db, labels=("AI", "REAL"), grade="SAFE_LIKELY_REAL", classifier=False)  # 마지막 답 REAL
        _add(db, mode="mock")                               # 뺌
        _add(db, source="recompress")                       # 뺌
        _add(db, labels=("UNKNOWN",))                       # 뺌
        db.commit()
    added = Counter(fr.load_rows(None)) - before
    assert added == Counter([("meta·dl 그대로", "REAL", "SAFE_LIKELY_REAL"), ("meta·분류기", "REAL", "WARNING_AI_SUSPECTED")])
