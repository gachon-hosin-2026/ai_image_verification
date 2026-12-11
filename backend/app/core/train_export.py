# 학습 데이터 내보내기 코드 (결과 화면 설문에서 사진 학습 데이터 동의를 한 사진만)
# 1. TRAIN_EXPORT_DIR/<동의한 날짜>/ 에 원본, 분석 결과 json, 설문 답 json 을 복사함
#    → 구글 드라이브 데스크톱 앱이 동기화하는 폴더로 지정하면 드라이브에 올라감
# 2. 같은 이름 파일이 있으면 건너뜀 (덮어쓰지 않음). 지우는 동작은 없음
# 3. 업로드한 사진만 복사함 → URL 분석 이미지와 재압축 테스트 기록은 제외
# 4. 실패해도 예외를 밖으로 던지지 않음 → 피드백 저장은 그대로 성공하고 경고 로그만 남김
from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

from app.core.config import BASE_DIR
from app.db.models import Analysis, Feedback, as_utc

logger = logging.getLogger(__name__)

# 복사하는 분석 종류
EXPORT_SOURCE_TYPES = {"upload"}


# 동의한 분석 1건을 학습 데이터 폴더로 복사 → 세 파일이 폴더에 다 있으면 True
# 1. export_dir 이 비었거나 업로드 사진이 아니면 아무것도 안 하고 False
# 2. 날짜 폴더는 동의한 날짜 (서버 PC 시각)
#    → 다른 날 다시 동의하면 그날 폴더에도 복사됨
def export_for_training(export_dir: str, analysis: Analysis, feedback: Feedback) -> bool:
    if not export_dir or analysis.source_type not in EXPORT_SOURCE_TYPES:
        return False
    try:
        original = BASE_DIR / analysis.original_path
        if not original.is_file():
            logger.warning("학습 데이터 내보내기: 원본 파일이 없음 (%s)", analysis.id)
            return False
        out_dir = Path(export_dir) / datetime.now().strftime("%Y-%m-%d")
        out_dir.mkdir(parents=True, exist_ok=True)
        _copy_new(original, out_dir / original.name)
        _write_new_json(out_dir / f"{analysis.id}_result.json", _result_info(analysis))
        _write_new_json(out_dir / f"{analysis.id}_feedback_{feedback.id}.json", _feedback_info(feedback))
        return True
    except Exception:
        logger.warning("학습 데이터 내보내기 실패 (%s)", analysis.id, exc_info=True)
        return False


# 파일이 없을 때만 복사 ("xb" 모드 → 이미 있으면 FileExistsError 라서 덮어쓰지 않음)
def _copy_new(src: Path, dst: Path) -> None:
    try:
        with src.open("rb") as f_in, dst.open("xb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    except FileExistsError:
        pass


# 파일이 없을 때만 json 저장
def _write_new_json(path: Path, data: dict) -> None:
    try:
        with path.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except FileExistsError:
        pass


# 분석 결과 json 내용 (점수, 등급, 수치 등 응답 JSON 전체 포함)
def _result_info(a: Analysis) -> dict:
    return {
        "analysis_id": a.id,
        "analyzed_at": as_utc(a.created_at).isoformat() if a.created_at else None,
        "mode": a.mode,
        "source_type": a.source_type,
        "mime": a.mime,
        "width": a.width,
        "height": a.height,
        "sha256": a.sha256,
        "original_file": Path(a.original_path).name,
        "result": a.result_json,
    }


# 설문 답 json 내용
def _feedback_info(fb: Feedback) -> dict:
    return {
        "feedback_id": fb.id,
        "analysis_id": fb.analysis_id,
        "submitted_at": as_utc(fb.created_at).isoformat() if fb.created_at else None,
        "user_label": fb.user_label,
        **(fb.answers or {}),
        "comment": fb.comment,
    }
