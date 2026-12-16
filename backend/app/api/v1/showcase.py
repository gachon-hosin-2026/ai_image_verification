# 첫 화면 "이 사진은 안전할까요?" 예시 API (GET /api/v1/showcase)
# 1. 팀이 고른 예전 분석 결과 몇 개를 첫 화면 슬라이드용으로 돌려줌 → 다시 분석하지 않고 DB 에 저장된 결과를 그대로 씀
# 2. 기본은 저장소에 든 예시 8장 (서버 시작 때 등록, core/showcase_examples.py)
#    → SHOWCASE_FILE(JSON, Git 에 없음)이 있으면 그 목록을 대신 씀. 형식: ["검사번호", "검사번호", ...] ([] 면 예시 구역을 숨김)
# 3. 첫 화면은 접근 키를 넣기 전에도 보이므로 이 API 는 키 없이 열림 (main.py 에서 키 검사 라우터와 따로 붙임)
#    → 목록에 적은 결과만 나가고, 나가는 값도 점수·등급·조작 범위·미리보기 주소뿐 (세부 수치·출처 주소는 안 나감)
# 4. 목록 파일의 형식이 틀리면 빈 목록 → 화면은 예시 구역을 숨김. 틀린 줄·없는 검사번호는 그 줄만 건너뜀
# 5. 사진은 원본 대신 작은 미리보기(긴 변 960px JPEG)를 처음 요청 때 한 번 만들어 결과 폴더에 두고 씀
#    → 원본(장당 최대 수 MB)을 첫 화면에서 12장씩 받으면 느리고, 큰 PNG 를 그리는 동안 넘김 애니메이션이 끊김
#    → 원본을 못 읽으면 그 예시만 건너뜀
from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps
from pydantic import BaseModel

from app.core.config import BASE_DIR, RESULTS_DIR, get_settings
from app.core.showcase_examples import example_ids
from app.db.database import SessionLocal
from app.db.models import Analysis
from app.schemas.analysis import AnalysisResponse, Grade, ManipulationScope

logger = logging.getLogger("uvicorn.error")
router = APIRouter(prefix="/api/v1", tags=["showcase"])

MAX_ITEMS = 12
PREVIEW_SIDE = 960  # 가운데 사진 360px × 고해상도 화면 2배 + 여유


class ShowcaseItem(BaseModel):
    analysis_id: str
    authenticity_score: int
    grade: Grade
    manipulation_scope: ManipulationScope
    image_url: str


class ShowcaseResponse(BaseModel):
    items: list[ShowcaseItem]


# 목록 파일 읽기 → [검사번호] (없으면 기본 예시, 형식이 틀리면 빈 목록)
def _read_ids(path: Path) -> list[str]:
    if not path.is_file():
        return example_ids()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning("첫 화면 예시 목록(%s)을 읽지 못해 예시를 보여주지 않습니다: %s", path.name, e)
        return []
    if not isinstance(data, list):
        return []
    ids: list[str] = []
    for raw in data:
        if not isinstance(raw, str):
            continue
        try:
            ids.append(str(uuid.UUID(raw)))
        except ValueError:
            continue
        if len(ids) >= MAX_ITEMS:
            break
    return ids


# 미리보기 만들기 (이미 있으면 그대로) → 결과 폴더 기준 파일 이름, 실패하면 None
def _preview(row: Analysis) -> str | None:
    name = f"{row.id}_preview.jpg"
    out = RESULTS_DIR / name
    if out.is_file():
        return name
    try:
        with Image.open(BASE_DIR / row.original_path) as img:
            im = ImageOps.exif_transpose(img).convert("RGB")
            im.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
            tmp = out.with_suffix(".tmp")
            im.save(tmp, "JPEG", quality=82, optimize=True)
            tmp.replace(out)
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        logger.warning("첫 화면 예시 미리보기를 만들지 못해 건너뜁니다 (%s): %s", row.id, e)
        return None
    return name


def _showcase_sync() -> ShowcaseResponse:
    path = Path(get_settings().SHOWCASE_FILE)
    if not path.is_absolute():
        path = BASE_DIR / path
    items: list[ShowcaseItem] = []
    with SessionLocal() as db:
        for analysis_id in _read_ids(path):
            row = db.get(Analysis, analysis_id)
            if row is None:
                continue
            name = _preview(row)
            if name is None:
                continue
            r = AnalysisResponse.model_validate(row.result_json)
            items.append(ShowcaseItem(
                analysis_id=r.analysis_id,
                authenticity_score=r.authenticity_score,
                grade=r.grade,
                manipulation_scope=r.manipulation_scope,
                image_url=f"/static/results/{name}",
            ))
    return ShowcaseResponse(items=items)


@router.get("/showcase", response_model=ShowcaseResponse, summary="첫 화면 예시 목록")
async def showcase() -> ShowcaseResponse:
    return await run_in_threadpool(_showcase_sync)
