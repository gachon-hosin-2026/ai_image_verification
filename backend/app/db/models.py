# DB 테이블 정의 코드
# 1. analyses: 분석 1건마다 1줄 저장 (점수, 원본 경로, 응답 JSON 전체). 그래서 캐시·재압축 테스트에 재사용
# 2. feedbacks: 사용자 피드백 저장. 나중에 Active Learning 학습 데이터로 사용
# 3. train_consent: 학습 데이터 활용에 동의했는지 (결과 화면 피드백에서 동의하면 켜짐. 예전 업로드 화면 동의 기록도 남아 있음)
# 4. feedbacks.answers: 결과 화면 설문 답 (도구, 경로, 결과 평가, 동의, 내보냄 여부)
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


# 저장 시각 (UTC)
def _now() -> datetime:
    return datetime.now(timezone.utc)


# DB 에서 읽은 시각 → UTC 시각
# 1. SQLite 는 시간대 없이 돌려주므로 UTC 를 붙임 (저장은 _now 의 UTC). PostgreSQL 은 시간대가 있어 그대로
def as_utc(t: datetime) -> datetime:
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t


# 분석 결과 1건 (캐시·재압축 테스트·피드백에 씀)
class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)  # UUID
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    mode: Mapped[str] = mapped_column(String(16))                   # mock / production
    source_type: Mapped[str] = mapped_column(String(16))            # upload / url / recompress
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    parent_id: Mapped[str | None] = mapped_column(String(36), nullable=True)  # 재압축 테스트의 원본 ID

    mime: Mapped[str] = mapped_column(String(32))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    phash: Mapped[str] = mapped_column(String(64), index=True)
    original_path: Mapped[str] = mapped_column(Text)                # 원본 파일 경로 (무손실)
    train_consent: Mapped[bool] = mapped_column(Boolean, default=False)  # 학습 데이터 활용 동의

    authenticity_score: Mapped[int] = mapped_column(Integer)
    grade: Mapped[str] = mapped_column(String(48))
    manipulation_scope: Mapped[str] = mapped_column(String(32))
    latency_ms: Mapped[int] = mapped_column(Integer)
    result_json: Mapped[dict] = mapped_column(JSON)                 # 응답 JSON 전체

    feedbacks: Mapped[list["Feedback"]] = relationship(back_populates="analysis")


# 사용자 피드백 1건 (어느 분석에 대한 것인지 analysis_id 로 연결)
class Feedback(Base):
    __tablename__ = "feedbacks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id"), index=True)
    user_label: Mapped[str] = mapped_column(String(16))             # REAL / AI / EDITED / UNKNOWN
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    answers: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # 결과 화면 설문 답 (도구, 경로, 결과 평가, 동의, 내보냄 여부). 예전 기록은 NULL

    analysis: Mapped[Analysis] = relationship(back_populates="feedbacks")
