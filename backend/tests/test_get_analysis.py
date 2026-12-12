# 검사번호로 결과 조회 테스트 (GET /api/v1/analysis/{analysis_id})
# 1. 실행: backend 폴더에서 python -m pytest tests/test_get_analysis.py -q


# 1. 분석한 결과를 검사번호로 다시 불러오면 점수·등급·이미지 주소가 같음
def test_get_analysis_returns_saved_result(client, auth, png_bytes):
    r = client.post("/api/v1/analyze/image", headers=auth, files={"file": ("s.png", png_bytes, "image/png")})
    assert r.status_code == 200
    first = r.json()
    got = client.get(f"/api/v1/analysis/{first['analysis_id']}", headers=auth)
    assert got.status_code == 200
    body = got.json()
    for key in ("analysis_id", "authenticity_score", "grade", "manipulation_scope", "breakdown", "visual_artifacts"):
        assert body[key] == first[key]


# 2. 없는 검사번호는 404 ANALYSIS_NOT_FOUND
def test_get_analysis_not_found(client, auth):
    r = client.get("/api/v1/analysis/00000000-0000-0000-0000-000000000000", headers=auth)
    assert r.status_code == 404
    assert r.json()["error_code"] == "ANALYSIS_NOT_FOUND"


# 3. UUID 형식이 아니면 422 (DB 를 찾지 않음)
def test_get_analysis_rejects_bad_id(client, auth):
    r = client.get("/api/v1/analysis/not-a-uuid", headers=auth)
    assert r.status_code == 422
