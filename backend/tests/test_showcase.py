# 첫 화면 예시 API 테스트 (GET /api/v1/showcase)
# 1. 실행: backend 폴더에서 python -m pytest tests/test_showcase.py -q
import hashlib
import io
import json

import pytest
from PIL import Image

from app.api.v1 import showcase
from app.core.config import BASE_DIR, RESULTS_DIR, get_settings
from app.core.showcase_examples import EXAMPLES_DIR, example_ids, make_ela_images, register_examples
from app.db.database import SessionLocal
from app.db.models import Analysis


# 목록 파일 경로를 테스트용 임시 파일로 바꿈
@pytest.fixture
def showcase_file(tmp_path, monkeypatch):
    path = tmp_path / "showcase.json"
    monkeypatch.setattr(get_settings(), "SHOWCASE_FILE", str(path))
    return path


def _analyze(client, auth, png_bytes) -> dict:
    r = client.post("/api/v1/analyze/image", headers=auth, files={"file": ("s.png", png_bytes, "image/png")})
    assert r.status_code == 200
    return r.json()


# 1. 목록 파일이 없으면 저장소에 든 기본 예시 8장 (접근 키 없이도 200). 리포트에 쓰는 사진·히트맵도 열림
def test_showcase_without_file_uses_bundled_examples(client, auth, showcase_file):
    r = client.get("/api/v1/showcase")
    assert r.status_code == 200
    items = r.json()["items"]
    assert [it["analysis_id"] for it in items] == example_ids()
    assert len(items) == 8
    for it in items:
        assert client.get(it["image_url"]).status_code == 200
        full = client.get(f"/api/v1/analysis/{it['analysis_id']}", headers=auth).json()
        assert full["authenticity_score"] == it["authenticity_score"]
        for key in ("original_url", "gradcam_url"):
            assert client.get(full["visual_artifacts"][key]).status_code == 200


# 1-1. 다시 등록해도 늘어나지 않고, 지워진 사진과 편집 흔적 그림은 다시 만듦
def test_register_examples_again_restores_files(client):
    first = example_ids()[0]
    with SessionLocal() as db:
        before = db.query(Analysis).count()
        original = BASE_DIR / db.get(Analysis, first).original_path
    ela = RESULTS_DIR / f"{first}_ela.png"
    make_ela_images()
    original.unlink()
    ela.unlink()
    register_examples()
    make_ela_images()
    with SessionLocal() as db:
        assert db.query(Analysis).count() == before
    assert original.is_file() and ela.is_file()


# 1-2. 저장소에 올라간 예시 사진에는 위치 정보(GPS)가 없고, 적힌 sha256 과 같은 파일
def test_bundled_examples_have_no_gps():
    for it in json.loads((EXAMPLES_DIR / "examples.json").read_text(encoding="utf-8")):
        raw = (EXAMPLES_DIR / it["photo"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == it["sha256"]
        assert not dict(Image.open(io.BytesIO(raw)).getexif().get_ifd(0x8825))


# 1-3. 빈 목록 파일이면 예시 구역을 숨길 수 있음
def test_showcase_empty_list_hides_examples(client, showcase_file):
    showcase_file.write_text("[]", encoding="utf-8")
    assert client.get("/api/v1/showcase").json() == {"items": []}


# 2. 목록에 적은 검사번호는 점수·등급·이미지 주소를 키 없이 돌려줌. 세부 수치는 안 나감
def test_showcase_returns_listed_results(client, auth, png_bytes, showcase_file):
    first = _analyze(client, auth, png_bytes)
    showcase_file.write_text(json.dumps([first["analysis_id"]]), encoding="utf-8")
    r = client.get("/api/v1/showcase")
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 1
    item = items[0]
    assert item["analysis_id"] == first["analysis_id"]
    assert item["authenticity_score"] == first["authenticity_score"]
    assert item["grade"] == first["grade"]
    assert item["image_url"] == f"/static/results/{first['analysis_id']}_preview.jpg"
    assert "metrics" not in item and "breakdown" not in item
    # 미리보기는 실제로 열리는 작은 JPEG
    img = client.get(item["image_url"])
    assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"
    assert max(Image.open(io.BytesIO(img.content)).size) <= showcase.PREVIEW_SIDE


# 2-1. 원본 파일이 없어 미리보기를 못 만들면 그 예시만 건너뜀
def test_showcase_skips_missing_original(client, auth, png_bytes, showcase_file):
    first = _analyze(client, auth, png_bytes)
    second = _analyze(client, auth, png_bytes[:-1] + b"\x00")
    with SessionLocal() as db:
        row = db.get(Analysis, second["analysis_id"])
        (BASE_DIR / row.original_path).unlink()
    (RESULTS_DIR / f"{second['analysis_id']}_preview.jpg").unlink(missing_ok=True)
    showcase_file.write_text(json.dumps([second["analysis_id"], first["analysis_id"]]), encoding="utf-8")
    items = client.get("/api/v1/showcase").json()["items"]
    assert [it["analysis_id"] for it in items] == [first["analysis_id"]]


# 3. 형식이 틀린 줄·없는 검사번호는 건너뛰고 나머지만 보여줌
def test_showcase_skips_bad_entries(client, auth, png_bytes, showcase_file):
    first = _analyze(client, auth, png_bytes)
    showcase_file.write_text(json.dumps([
        {"id": first["analysis_id"]},
        3,
        "not-a-uuid",
        "00000000-0000-0000-0000-000000000000",
        first["analysis_id"],
    ]), encoding="utf-8")
    items = client.get("/api/v1/showcase").json()["items"]
    assert [it["analysis_id"] for it in items] == [first["analysis_id"]]


# 4. JSON 이 깨졌거나 목록이 아니면 빈 목록 (500 아님)
@pytest.mark.parametrize("text", ["{broken", '{"id": "x"}'])
def test_showcase_bad_file_is_empty(client, showcase_file, text):
    showcase_file.write_text(text, encoding="utf-8")
    r = client.get("/api/v1/showcase")
    assert r.status_code == 200
    assert r.json() == {"items": []}


# 5. 최대 개수까지만 돌려줌
def test_showcase_caps_items(client, auth, png_bytes, showcase_file):
    first = _analyze(client, auth, png_bytes)
    showcase_file.write_text(json.dumps([first["analysis_id"]] * 20), encoding="utf-8")
    assert len(client.get("/api/v1/showcase").json()["items"]) == showcase.MAX_ITEMS
