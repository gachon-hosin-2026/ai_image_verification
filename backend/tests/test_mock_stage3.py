# Mock 모드 딥러닝(Stage 3) 연결 테스트 — MOCK_STAGE3 설정을 켜고 모델 파일이 있을 때만 진짜로 동작하는지
# 1. 진짜 detector.onnx 대신 onnx 로 아주 작은 가짜 모델을 tmp_path 에 만들어 씀 (test_stage3_model.py 와 같은 입출력 이름)
#    → 설정·모델 경로를 테스트 안에서 직접 정하므로 backend/models 에 진짜 모델이 있든 없든 결과가 같음
# 2. 실행: backend 폴더에서 python -m pytest tests/test_mock_stage3.py -q (onnx 가 없으면 가짜 모델이 필요한 테스트만 건너뜀)
import io
import logging
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import app.main as main_module
from app.core.config import Settings
from app.pipeline import orchestrator, stage3_model
from app.pipeline.orchestrator import DETAIL_DL_FAILED, DETAIL_DL_NOT_READY, ArtifactPaths, LoadedModels, stage_ready
from app.pipeline.stage0_preprocess import preprocess_bytes

MODEL_FILE = "detector.onnx"
DL_FACTOR = "딥러닝 시각 패턴 분석"


# 가짜 detector.onnx 만들기 (test_stage3_model.py 와 같은 방식)
# 1. input (N,3,224,224) → p_real = sigmoid(2×전체 평균) (N,1), patch_map = sigmoid(2×14×14 칸 평균) (N,16,16)
# 2. onnx 패키지가 없으면 이 픽스처를 쓰는 테스트만 건너뜀 → 나머지 테스트는 항상 실행
@pytest.fixture
def fake_model(tmp_path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Mul", ["m", "two"], ["m2"]),
        helper.make_node("Sigmoid", ["m2"], ["p"]),
        helper.make_node("Unsqueeze", ["p", "ax1"], ["p_real"]),
        helper.make_node("AveragePool", ["input"], ["pool"], kernel_shape=[14, 14], strides=[14, 14]),
        helper.make_node("ReduceMean", ["pool"], ["pm"], axes=[1], keepdims=0),
        helper.make_node("Mul", ["pm", "two"], ["pm2"]),
        helper.make_node("Sigmoid", ["pm2"], ["patch_map"]),
    ]
    graph = helper.make_graph(
        nodes, "fake_detector",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 224, 224])],
        [
            helper.make_tensor_value_info("p_real", TensorProto.FLOAT, ["batch", 1]),
            helper.make_tensor_value_info("patch_map", TensorProto.FLOAT, ["batch", 16, 16]),
        ],
        initializer=[
            helper.make_tensor("two", TensorProto.FLOAT, [], [2.0]),
            helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path / "models" / MODEL_FILE
    path.parent.mkdir()
    onnx.save(model, str(path))
    return path


# 가짜 모델을 불러온 세션 (stage3_model.load_model 그대로 사용)
@pytest.fixture
def session(fake_model):
    return stage3_model.load_model(fake_model)


# 테스트용 설정 (.env 값과 상관없이 여기서 정한 값만 씀)
def _settings(mock: bool = True, stage3: bool = True) -> Settings:
    return Settings(USE_MOCK_PIPELINE=mock, MOCK_STAGE3=stage3, ONNX_MODEL_FILE=MODEL_FILE, MOCK_SCORE_MODE="fixed")


# 텍스처 JPEG 바이트 (시드 고정)
def _jpeg(seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.clip(cv2.GaussianBlur(rng.normal(128, 50, (480, 640, 3)).astype(np.float32), (0, 0), 1.2), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


# 결과 이미지 경로를 tmp_path 안으로 (실제 static/results 를 건드리지 않음)
def _paths(tmp_path: Path, name: str) -> ArtifactPaths:
    return ArtifactPaths(original=tmp_path / f"{name}_orig.jpg", gradcam=tmp_path / f"{name}_gradcam.png", ela=tmp_path / f"{name}_ela.png")


# 저장된 이미지를 RGB 배열로 읽기
def _read(path: Path) -> np.ndarray:
    return cv2.imread(str(path))


# ── 서버 시작 때 모델 불러오기 (_load_mock_stage3) ──────────

# 1. 꺼짐(기본) → 파일이 있어도 불러오지 않음 / Production 설정이면 이 함수는 손대지 않음
def test_load_off_returns_none(fake_model):
    assert main_module._load_mock_stage3(_settings(stage3=False), fake_model.parent) is None
    assert main_module._load_mock_stage3(_settings(mock=False, stage3=True), fake_model.parent) is None


# 2. 켜짐 + 파일 없음 → None + 경고 로그 (서버는 정상)
def test_load_on_missing_file(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger=main_module.logger.name):
        assert main_module._load_mock_stage3(_settings(), tmp_path) is None
    assert any("Mock 딥러닝 모델 로드 실패" in r.getMessage() for r in caplog.records)


# 3. 켜짐 + 깨진 파일 → None + 경고 로그 (onnxruntime 오류도 서버를 멈추지 않음)
def test_load_on_broken_file(tmp_path, caplog):
    (tmp_path / MODEL_FILE).write_bytes(b"not an onnx model")
    with caplog.at_level(logging.WARNING, logger=main_module.logger.name):
        assert main_module._load_mock_stage3(_settings(), tmp_path) is None
    assert any("Mock 딥러닝 모델 로드 실패" in r.getMessage() for r in caplog.records)


# 4. 켜짐 + 파일 있음 → 실제 세션
def test_load_on_with_file(fake_model):
    sess = main_module._load_mock_stage3(_settings(), fake_model.parent)
    assert sess is not None
    assert "p_real" in [o.name for o in sess.get_outputs()]


# 메타 분류기 파일이 없거나 깨졌으면 None + 경고 로그 → lifespan 이 dl 방식으로 시작 (분석 503 없음)
def test_load_meta_missing_or_broken(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger=main_module.logger.name):
        assert main_module._load_meta_or_none(tmp_path / "meta_xgb.joblib") is None
        (tmp_path / "broken.joblib").write_bytes(b"not a joblib")
        assert main_module._load_meta_or_none(tmp_path / "broken.joblib") is None
    assert sum("dl 점수 방식으로 시작" in r.getMessage() for r in caplog.records) == 2


# 구간 제한 없는 예전 분류기 파일(meta_exp013 등)도 None → dl 방식 / 구간 있는 파일은 그대로 불러옴
def test_load_meta_requires_gate(tmp_path, caplog):
    import joblib

    from tests.test_stage4_ensemble import ConstModel
    from app.pipeline import stage4_ensemble as s4

    old, new = tmp_path / "old.joblib", tmp_path / "new.joblib"
    joblib.dump({"model": ConstModel(), "features": list(s4.FEATURE_ORDER), "info": {"name": "meta_exp013"}}, old)
    joblib.dump({"model": ConstModel(), "features": list(s4.FEATURE_ORDER), "info": {}, "gate": [0.3, 0.8]}, new)
    with caplog.at_level(logging.WARNING, logger=main_module.logger.name):
        assert main_module._load_meta_or_none(old) is None
    assert any("구간 제한 없는 예전 메타 분류기(meta_exp013)" in r.getMessage() for r in caplog.records)
    assert main_module._load_meta_or_none(new).gate == (0.3, 0.8)


# ── 단계 준비 여부 (stage_ready) ───────────────────────────

# 5. 모델 세션이 있을 때만 dl True, 나머지는 항상 True
def test_stage_ready():
    expected_off = {"dl": False, "fft": True, "ela": True, "exif": True}
    assert stage_ready(None) == expected_off
    assert stage_ready(LoadedModels()) == expected_off
    assert stage_ready(LoadedModels(onnx_session=object()))["dl"] is True


# ── Mock 분석 (_run_mock) ─────────────────────────────────

# 6. 모델 있음 → 딥러닝 줄·실사 확률이 run_model 결과와 같고, Grad-CAM 은 MOCK 이미지가 아닌 진짜 히트맵
def test_run_mock_with_model(tmp_path, session):
    pre = preprocess_bytes(_jpeg(1))
    expected = stage3_model.run_model(session, pre.model_tensor, pre.original_rgb, tmp_path / "direct_gradcam.png")

    paths = _paths(tmp_path, "on")
    r = orchestrator._run_mock(pre, "on", _settings(), paths, LoadedModels(onnx_session=session))
    dl = r.breakdown[0]
    assert (dl.factor, dl.delta, dl.detail) == (DL_FACTOR, expected.dl_delta, expected.dl_detail)
    assert r.metrics.dl_human_prob == expected.dl_human_prob
    assert r.authenticity_score == 38  # 점수는 계속 Mock

    orchestrator._write_mock_gradcam(pre.original_rgb, tmp_path / "mock_gradcam.png")
    saved = _read(paths.gradcam)
    assert np.array_equal(saved, _read(tmp_path / "direct_gradcam.png"))  # run_model 이 만든 히트맵 그대로
    assert not np.array_equal(saved, _read(tmp_path / "mock_gradcam.png"))  # MOCK 이미지가 아님


# 7. 모델 없음 → 지금 동작 그대로 (0점 + "기능 구현 안됨", 실사 확률 Mock 값, MOCK 히트맵)
@pytest.mark.parametrize("models", [None, LoadedModels()])
def test_run_mock_without_model(tmp_path, models):
    pre = preprocess_bytes(_jpeg(2))
    paths = _paths(tmp_path, "off")
    r = orchestrator._run_mock(pre, "off", _settings(stage3=False), paths, models)
    dl = r.breakdown[0]
    assert (dl.factor, dl.delta, dl.detail) == (DL_FACTOR, 0, DETAIL_DL_NOT_READY)
    assert r.metrics.dl_human_prob == orchestrator._SAMPLE_METRICS.dl_human_prob

    orchestrator._write_mock_gradcam(pre.original_rgb, tmp_path / "mock_gradcam.png")
    assert np.array_equal(_read(paths.gradcam), _read(tmp_path / "mock_gradcam.png"))


# 8. 모델은 있는데 추론 중 오류 → 분석은 계속, 딥러닝 줄 "분석 실패" 0점 + 실사 확률 0.5(중립) + MOCK 히트맵
def test_run_mock_model_error(tmp_path, monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise RuntimeError("테스트용 추론 오류")

    monkeypatch.setattr(stage3_model, "run_model", boom)
    pre = preprocess_bytes(_jpeg(3))
    paths = _paths(tmp_path, "err")
    with caplog.at_level(logging.WARNING, logger=orchestrator.logger.name):
        r = orchestrator._run_mock(pre, "err", _settings(), paths, LoadedModels(onnx_session=object()))
    assert (r.breakdown[0].delta, r.breakdown[0].detail) == (0, DETAIL_DL_FAILED)
    assert r.metrics.dl_human_prob == orchestrator.DL_NEUTRAL_PROB == 0.5  # 가짜 값(0.31)이 아님
    assert any("Mock 딥러닝 추론 실패" in rec.getMessage() for rec in caplog.records)

    orchestrator._write_mock_gradcam(pre.original_rgb, tmp_path / "mock_gradcam.png")
    assert np.array_equal(_read(paths.gradcam), _read(tmp_path / "mock_gradcam.png"))


# ── API 전체 (서버에 모델이 올라간 상태) ─────────────────────

# 9. 서버가 모델을 불러온 상태 → /health dl True, 분석 응답의 딥러닝 줄이 실제 모델 결과
#    (conftest 의 client 는 MOCK_STAGE3=false 로 켜졌으므로, 이 테스트 동안만 app.state.models 를 바꿔 넣음)
#    → conftest 의 app_models 로 넣고 끝나면 원래 값으로 되돌림 (pytest 9.2.0 에서는 monkeypatch 가 되돌릴 때 State 의 값을 지움 (9.1.1 이하는 정상 복원))
def test_api_with_model(client, auth, session, app_models, tmp_path):
    app_models(LoadedModels(onnx_session=session))
    assert client.get("/health").json()["stages"]["dl"] is True

    raw = _jpeg(4)
    r = client.post("/api/v1/analyze/image", headers=auth, files={"file": ("t.jpg", raw, "image/jpeg")})
    assert r.status_code == 200, r.text
    d = r.json()
    pre = preprocess_bytes(raw)
    expected = stage3_model.run_model(session, pre.model_tensor, pre.original_rgb, tmp_path / "direct_gradcam.png")
    assert (d["breakdown"][0]["delta"], d["breakdown"][0]["detail"]) == (expected.dl_delta, expected.dl_detail)
    assert d["metrics"]["dl_human_prob"] == expected.dl_human_prob


# 10. 서버에 모델이 없는 상태(기본) → /health dl False
def test_api_without_model(client):
    assert client.get("/health").json()["stages"]["dl"] is False


# 딥러닝 모델 지문: 같은 모델이면 같은 값, 분류기 파일의 지문이 지금 모델과 다르거나 없으면 None → dl 방식
def test_meta_detector_fingerprint(tmp_path, session, caplog):
    import joblib

    from tests.test_stage4_ensemble import ConstModel
    from app.pipeline import stage4_ensemble as s4

    fp = stage3_model.fingerprint(session)
    assert len(fp) == 6 and fp == stage3_model.fingerprint(session)
    assert stage3_model.same_fingerprint(fp, [v + 5e-4 for v in fp])
    assert not stage3_model.same_fingerprint(fp, [fp[0] + 0.01, *fp[1:]])

    def save(name, detector):
        path = tmp_path / name
        bundle = {"model": ConstModel(), "features": list(s4.FEATURE_ORDER), "info": {"name": name}, "gate": [0.3, 0.8]}
        if detector is not None:
            bundle["detector"] = detector
        joblib.dump(bundle, path)
        return path

    assert main_module._load_meta_or_none(save("same", fp), session).detector == fp
    with caplog.at_level(logging.WARNING, logger=main_module.logger.name):
        assert main_module._load_meta_or_none(save("other", [fp[0] + 0.2, *fp[1:]]), session) is None
        assert main_module._load_meta_or_none(save("none", None), session) is None
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "학습 때와 다른 딥러닝 모델" in msgs and "지문이 없어" in msgs
