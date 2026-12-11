# 결과 화면 설문 + 학습 데이터 내보내기 테스트 (POST /api/v1/feedback, core/train_export.py)
# 1. 내보내기 폴더는 tmp_path 만 씀 → 내 PC 의 다른 폴더나 드라이브는 건드리지 않음
# 2. TRAIN_EXPORT_DIR 은 monkeypatch 로 테스트 동안만 바꿈 (끝나면 원래 값)
# 3. 실행: backend 폴더에서 python -m pytest tests/test_feedback_survey.py -q
import json
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, inspect, text

from app.core.config import get_settings
from app.core.train_export import export_for_training
from app.db.database import SessionLocal, _add_missing_columns
from app.db.models import Analysis, Feedback, as_utc


# 업로드 분석 1건 → analysis_id
def _upload(client, auth, png_bytes) -> str:
    r = client.post("/api/v1/analyze/image", headers=auth, files={"file": ("s.png", png_bytes, "image/png")})
    assert r.status_code == 200
    return r.json()["analysis_id"]


# 설문 보내기 → 응답 JSON (기본: AI 이미지, 맞았어요)
def _feedback(client, auth, aid: str, **extra) -> dict:
    body = {"analysis_id": aid, "user_label": "AI", "result_check": "RIGHT", **extra}
    r = client.post("/api/v1/feedback", headers=auth, json=body)
    assert r.status_code == 201, r.text
    return r.json()


# 내보내기 폴더 안의 파일 이름 목록 (날짜 폴더 포함 전체)
def _files(root) -> list[str]:
    return sorted(p.name for p in root.rglob("*") if p.is_file())


# 1. 설문 답이 feedbacks.answers 에 저장됨. "실제 사진" 인데 도구가 같이 오면 도구는 버림
def test_survey_answers_saved(client, auth, png_bytes):
    aid = _upload(client, auth, png_bytes)
    r = _feedback(client, auth, aid, user_label="REAL", generator="GEMINI", route="kakaotalk", result_check="WRONG", comment="메모")
    assert r["saved_for_training"] is False
    with SessionLocal() as db:
        fb = db.get(Feedback, r["feedback_id"])
        assert fb.user_label == "REAL" and fb.comment == "메모"
        assert fb.answers == {"generator": None, "route": "kakaotalk", "result_check": "WRONG", "train_consent": False}


# 2. 동의 + 폴더 설정 → 동의 표시, 원본, 결과, 설문 파일 3개, 설문 답에 exported 표시
#    → 같은 분석에 다시 동의하면 설문 json 만 늘고 원본과 결과는 다시 쓰지 않음 (같은 날 기준)
def test_consent_exports_files(client, auth, png_bytes, tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "TRAIN_EXPORT_DIR", str(tmp_path))
    aid = _upload(client, auth, png_bytes)
    r1 = _feedback(client, auth, aid, generator="CHATGPT", route="camera", train_consent=True)
    assert r1["saved_for_training"] is True
    assert _files(tmp_path) == sorted([f"{aid}_orig.png", f"{aid}_result.json", f"{aid}_feedback_{r1['feedback_id']}.json"])
    with SessionLocal() as db:
        assert db.get(Analysis, aid).train_consent is True
        assert db.get(Feedback, r1["feedback_id"]).answers["exported"] is True
    info = json.loads(next(tmp_path.rglob(f"{aid}_feedback_*.json")).read_text(encoding="utf-8"))
    assert info["generator"] == "CHATGPT" and info["route"] == "camera"
    assert info["submitted_at"].endswith("+00:00")          # 시각에 UTC 표시가 붙음

    r2 = _feedback(client, auth, aid, train_consent=True)
    assert r2["saved_for_training"] is True
    assert len(_files(tmp_path)) == 4 and f"{aid}_feedback_{r2['feedback_id']}.json" in _files(tmp_path)


# 3. 동의 안 함 → 폴더 설정이 있어도 파일 없음, 동의 표시 그대로
def test_no_consent_no_files(client, auth, png_bytes, tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "TRAIN_EXPORT_DIR", str(tmp_path))
    aid = _upload(client, auth, png_bytes)
    assert _feedback(client, auth, aid)["saved_for_training"] is False
    assert _files(tmp_path) == []
    with SessionLocal() as db:
        assert db.get(Analysis, aid).train_consent is False


# 4. 동의했지만 폴더 설정 없음 → 동의 표시는 남고 복사는 안 함 (exported 표시도 없음)
def test_consent_without_dir(client, auth, png_bytes, monkeypatch):
    monkeypatch.setattr(get_settings(), "TRAIN_EXPORT_DIR", "")
    aid = _upload(client, auth, png_bytes)
    r = _feedback(client, auth, aid, train_consent=True)
    assert r["saved_for_training"] is False
    with SessionLocal() as db:
        assert db.get(Analysis, aid).train_consent is True
        assert "exported" not in db.get(Feedback, r["feedback_id"]).answers


# 5. 업로드가 아닌 기록(URL 분석)은 동의해도 복사하지 않음
def test_url_record_not_exported(tmp_path):
    a = Analysis(id="u1", source_type="url", original_path="app/static/results/u1_orig.jpg")
    assert export_for_training(str(tmp_path), a, Feedback(id=1, analysis_id="u1", user_label="AI")) is False
    assert _files(tmp_path) == []


# 6. 복사 실패(폴더 자리에 일반 파일) → 피드백은 201 로 저장, saved_for_training=false, 경고 로그
def test_export_failure_still_saves(client, auth, png_bytes, tmp_path, monkeypatch, caplog):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(get_settings(), "TRAIN_EXPORT_DIR", str(blocker))
    aid = _upload(client, auth, png_bytes)
    with caplog.at_level("WARNING", logger="app.core.train_export"):
        r = _feedback(client, auth, aid, train_consent=True)
    assert r["saved_for_training"] is False
    assert any("학습 데이터 내보내기 실패" in rec.getMessage() for rec in caplog.records)


# 7. 예전 DB: feedbacks 에 answers 칸이 없으면 추가, 예전 기록은 빈 값
#    → feedbacks 테이블이 아예 없는 DB 는 test_api.py 의 test_old_db_gets_new_column 이 확인
def test_old_db_gets_answers_column(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path}/old.db")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE analyses (id VARCHAR(36) PRIMARY KEY, train_consent BOOLEAN)"))
        c.execute(text("CREATE TABLE feedbacks (id INTEGER PRIMARY KEY, analysis_id VARCHAR(36), user_label VARCHAR(16))"))
        c.execute(text("INSERT INTO feedbacks (analysis_id, user_label) VALUES ('a', 'AI')"))
    _add_missing_columns(eng)
    assert "answers" in {col["name"] for col in inspect(eng).get_columns("feedbacks")}
    with eng.connect() as c:
        assert c.execute(text("SELECT answers FROM feedbacks")).scalar() is None


# 8. as_utc: 시간대 없는 시각(SQLite)은 UTC 를 붙이고, 있는 시각은 그대로
def test_as_utc():
    assert as_utc(datetime(2026, 12, 11, 8, 45)).isoformat() == "2026-12-11T08:45:00+00:00"
    kst = datetime(2026, 12, 11, 17, 45, tzinfo=timezone(timedelta(hours=9)))
    assert as_utc(kst) is kst


# 9. 모르는 선택지(경로, 도구, 결과 평가)는 422 (형식 검사가 먼저라 분석 기록이 없어도 422)
@pytest.mark.parametrize("field,value", [("route", "nope"), ("generator", "DALLE"), ("result_check", "MAYBE")])
def test_unknown_choice_rejected(client, auth, field, value):
    r = client.post("/api/v1/feedback", headers=auth, json={"analysis_id": "nope", "user_label": "AI", field: value})
    assert r.status_code == 422
