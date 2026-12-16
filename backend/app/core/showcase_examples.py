# 첫 화면 "이 사진은 안전할까요?" 기본 예시 등록 (서버 시작 때)
# 1. app/showcase_examples/ 의 사진 8장과 저장된 분석 결과(examples.json)를 DB·결과 폴더에 넣음
#    → 새로 받은 PC·공용 서버 모두 따로 등록하지 않아도 예시가 보임. 모델 파일이 없어도 됨 (다시 분석하지 않음)
# 2. 이미 등록돼 있으면 건너뜀. 결과 폴더만 비워졌으면 사진을 다시 넣음
# 3. 편집 흔적(ELA) 그림은 용량이 커서(8장 45MB) Git 에 없음 → 사진에서 다시 만듦 (make_ela_images, 서버가 켜진 뒤 뒤에서 돌림)
# 4. 사진은 찍은 팀원이 공개에 동의한 것과 AI 로 만든 것만, 위치 정보(GPS)는 지움
#    → 연구용 데이터셋(FODB 등) 사진은 재배포 금지라 넣지 말 것
# 5. 모델을 바꾸면 examples.json 의 결과도 새 모델로 다시 만들 것
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from app.core.config import APP_DIR, RESULTS_DIR
from app.db.database import SessionLocal
from app.db.models import Analysis
from app.pipeline import stage2_forensics
from app.pipeline.stage0_preprocess import preprocess_bytes

logger = logging.getLogger("uvicorn.error")

EXAMPLES_DIR = APP_DIR / "showcase_examples"


def _load() -> list[dict]:
    return json.loads((EXAMPLES_DIR / "examples.json").read_text(encoding="utf-8"))


# 화면에 나오는 순서대로 검사번호 (파일이 없거나 깨졌으면 빈 목록 → 예시 구역만 숨겨짐)
def example_ids() -> list[str]:
    try:
        return [it["result"]["analysis_id"] for it in _load()]
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning("기본 예시 목록을 읽지 못했습니다: %s", e)
        return []


# 결과 주소(/static/results/파일명) → 결과 폴더의 파일 경로
def _result_file(item: dict, key: str) -> Path:
    return RESULTS_DIR / Path(item["result"]["visual_artifacts"][key]).name


# 사진·히트맵을 결과 폴더에 복사하고 DB 에 없는 예시만 추가 (실패해도 서버는 켜짐)
def register_examples() -> None:
    try:
        with SessionLocal() as db:
            for it in _load():
                photo = _result_file(it, "original_url")
                for src, dst in ((it["photo"], photo), (it["heatmap"], _result_file(it, "gradcam_url"))):
                    if not dst.is_file():
                        shutil.copyfile(EXAMPLES_DIR / src, dst)
                r = it["result"]
                if db.get(Analysis, r["analysis_id"]) is None:
                    db.add(Analysis(
                        id=r["analysis_id"],
                        mode="production",
                        source_type="upload",
                        mime=it["mime"],
                        width=it["width"],
                        height=it["height"],
                        sha256=it["sha256"],
                        phash=it["phash"],
                        original_path=f"app/static/results/{photo.name}",
                        authenticity_score=r["authenticity_score"],
                        grade=r["grade"],
                        manipulation_scope=r["manipulation_scope"],
                        latency_ms=r["latency_ms"],
                        result_json=r,
                    ))
            db.commit()
    except Exception:
        logger.warning("첫 화면 기본 예시를 등록하지 못했습니다.", exc_info=True)


# 아직 없는 편집 흔적(ELA) 그림 만들기
# 1. 임시 파일에 만든 뒤 이름을 바꿈 → 도중에 서버를 꺼도 깨진 그림이 남지 않음
def make_ela_images() -> None:
    try:
        for it in _load():
            out = _result_file(it, "ela_url")
            if out.is_file():
                continue
            pre = preprocess_bytes((EXAMPLES_DIR / it["photo"]).read_bytes())
            tmp = out.with_suffix(".tmp")
            stage2_forensics.analyze_forensics(pre.original_rgb, pre.raw_bytes, pre.mime, tmp)
            tmp.replace(out)
    except Exception:
        logger.warning("기본 예시의 편집 흔적 그림을 만들지 못했습니다.", exc_info=True)
