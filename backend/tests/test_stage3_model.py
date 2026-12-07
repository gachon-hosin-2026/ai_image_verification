# Stage 3 딥러닝 추론·히트맵 테스트
# 1. 진짜 모델(1GB) 대신 onnx 로 아주 작은 가짜 모델을 메모리에서 만들어 씀 (밝을수록 실사 확률이 높게 나오도록)
#    → 실제 detector.onnx 와 같은 입출력 이름: input (N,3,224,224) → p_real (N,1), patch_map (N,16,16)
# 2. 전처리가 학습 코드(ml/02_normalize + ml/backbones.load_image)와 같은지 따로 확인
# 3. 실행: backend 폴더에서 python -m pytest tests/test_stage3_model.py -q
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402

from app.pipeline import stage3_model as s3  # noqa: E402
from app.pipeline.stage0_preprocess import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402


# 가짜 detector.onnx 만들기
# 1. p_real = sigmoid(2 × 전체 평균)  → 정규화된 값이라 밝은 이미지일수록 실사 확률이 높음
# 2. patch_map = sigmoid(2 × 14×14 칸 평균) → (N, 16, 16)
def _fake_model(path: Path, with_patch_map: bool = True) -> Path:
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Mul", ["m", "two"], ["m2"]),
        helper.make_node("Sigmoid", ["m2"], ["p"]),
        helper.make_node("Unsqueeze", ["p", "ax1"], ["p_real"]),
    ]
    outputs = [helper.make_tensor_value_info("p_real", TensorProto.FLOAT, ["batch", 1])]
    if with_patch_map:
        nodes += [
            helper.make_node("AveragePool", ["input"], ["pool"], kernel_shape=[14, 14], strides=[14, 14]),
            helper.make_node("ReduceMean", ["pool"], ["pm"], axes=[1], keepdims=0),
            helper.make_node("Mul", ["pm", "two"], ["pm2"]),
            helper.make_node("Sigmoid", ["pm2"], ["patch_map"]),
        ]
        outputs.append(helper.make_tensor_value_info("patch_map", TensorProto.FLOAT, ["batch", 16, 16]))
    graph = helper.make_graph(
        nodes, "fake_detector",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 224, 224])],
        outputs,
        initializer=[
            helper.make_tensor("two", TensorProto.FLOAT, [], [2.0]),
            helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


# 테스트용 가짜 ONNX 모델 (밝을수록 실사 확률이 높음)
@pytest.fixture
def session(tmp_path):
    return s3.load_model(_fake_model(tmp_path / "detector.onnx"))


# 한 가지 밝기로 채운 이미지
def _img(h: int, w: int, value: int) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


# Stage 3 실행 (히트맵은 tmp_path 에 저장)
def _run(session, rgb, tmp_path):
    return s3.run_model(session, np.zeros((1, 3, 224, 224), np.float32), rgb, tmp_path / "gradcam.png")


# ── 모델 불러오기 ─────────────────────────────────────────

# 모델 파일이 없으면 FileNotFoundError
def test_load_model_missing_file_raises_file_not_found(tmp_path):
    # main.py 가 FileNotFoundError 를 잡아서 서버는 켜고 분석만 503 으로 처리함
    with pytest.raises(FileNotFoundError):
        s3.load_model(tmp_path / "없는파일.onnx")


# 출력 형식이 다른 모델은 거부
def test_load_model_rejects_wrong_outputs(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["other"])], "bad",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 224, 224])],
        [helper.make_tensor_value_info("other", TensorProto.FLOAT, ["batch", 3, 224, 224])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(tmp_path / "bad.onnx"))
    with pytest.raises(ValueError):
        s3.load_model(tmp_path / "bad.onnx")


# ── 추론 결과 ─────────────────────────────────────────────

# 결과 값이 정상 범위
def test_run_model_returns_valid_result(session, tmp_path):
    r = _run(session, _img(600, 800, 200), tmp_path)
    assert 0.0 <= r.dl_human_prob <= 1.0
    assert r.dl_delta <= 0                          # 높을수록 실사 방향: 감점(음수) 또는 0
    assert "실사 확률" in r.dl_detail
    assert r.gradcam_image_path.exists()


# 가짜 모델: 밝은 이미지일수록 실사 확률이 높음 (입력이 제대로 전달되는지)
def test_brighter_image_gets_higher_prob_with_fake_model(session, tmp_path):
    # 가짜 모델은 밝을수록 실사 → 입력이 제대로 전달되는지 확인
    dark = _run(session, _img(300, 300, 10), tmp_path).dl_human_prob
    bright = _run(session, _img(300, 300, 245), tmp_path).dl_human_prob
    assert bright > dark


# 실사 확률 구간별 가감점이 등급 경계와 맞음
@pytest.mark.parametrize(
    "p, delta",
    [(1.0, 0), (0.80, 0), (0.79, -10), (0.55, -10), (0.54, -25), (0.30, -25), (0.29, -40), (0.0, -40)],
)
def test_verdict_tiers_follow_grade_boundaries(p, delta):
    assert s3.dl_verdict(p)[0] == delta


# NaN·범위 밖 확률도 오류 없이 처리
def test_verdict_handles_bad_values():
    assert s3.dl_verdict(float("nan"))[0] == s3.dl_verdict(0.5)[0]   # NaN → 0.5(중립 쪽)
    assert s3.dl_verdict(5.0)[0] == 0
    assert s3.dl_verdict(-1.0)[0] == -40


# ── 전처리: 학습 코드와 같아야 함 ──────────────────────────

# 학습 때 전처리를 그대로 따라 한 기준 값
def _train_reference(rgb: np.ndarray) -> np.ndarray:
    # ml 평가 도구의 서버 규칙(v288)과 같은 순서를 따로 구현:
    # 짧은 변 288 로 축소(LANCZOS) / 256 보다 작으면 256 으로 확대(BICUBIC) → 가운데 256 → 224(BICUBIC) → ImageNet 정규화
    img = Image.fromarray(rgb, "RGB")
    w, h = img.size
    if min(w, h) > 288:
        s = 288 / min(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
        w, h = img.size
    elif min(w, h) < 256:
        s = 256 / min(w, h)
        img = img.resize((max(256, round(w * s)), max(256, round(h * s))), Image.Resampling.BICUBIC)
        w, h = img.size
    left, top = (w - 256) // 2, (h - 256) // 2
    img = img.crop((left, top, left + 256, top + 256)).resize((224, 224), Image.Resampling.BICUBIC)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)[None]


# 서버 전처리 = 학습 전처리
@pytest.mark.parametrize("shape", [(3000, 4000), (480, 640), (200, 150), (256, 256), (288, 300), (1080, 1920), (4000, 6000)])
def test_prepare_input_matches_training_pipeline(shape):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    x, box = s3.prepare_input(rgb)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    np.testing.assert_allclose(x, _train_reference(rgb), atol=1e-5)
    l, t, r, b = box
    assert 0 <= l < r <= shape[1] and 0 <= t < b <= shape[0]


# 큰 사진은 먼저 줄인 다음 가운데를 자름
def test_prepare_input_shrinks_before_center_crop():
    # 큰 사진: 짧은 변 288 로 줄인 뒤 가운데 256 → 원본 짧은 변의 약 89%(256/288)를 봄 (예전처럼 가운데 256 픽셀만 보지 않음)
    # 가장자리 3% 만 검정, 안쪽 94% 는 하양 → 줄이고 잘랐다면 입력이 거의 하얀색
    rgb = _img(2000, 2000, 0)
    rgb[60:1940, 60:1940] = 255
    x, box = s3.prepare_input(rgb)
    white = (1.0 - IMAGENET_MEAN) / IMAGENET_STD
    np.testing.assert_allclose(x[0].mean(axis=(1, 2)), white, atol=2e-2)
    l, t, r, b = box
    assert (r - l) == pytest.approx(2000 * 256 / 288, abs=8) and (b - t) == pytest.approx(2000 * 256 / 288, abs=8)


# 원본이 이상해도 모델 입력으로 히트맵을 대신 만듦
def test_falls_back_to_model_tensor_when_original_is_broken(session, tmp_path):
    r = s3.run_model(session, np.zeros((1, 3, 224, 224), np.float32), np.zeros((5, 5), np.uint8), tmp_path / "g.png")
    assert r.dl_human_prob == pytest.approx(0.5, abs=1e-4)   # 입력 0 → sigmoid(0) = 0.5


# ── 히트맵 ───────────────────────────────────────────────

# 히트맵은 화면 표시 크기로 저장
def test_heatmap_is_saved_at_display_size(session, tmp_path):
    r = _run(session, _img(3000, 4000, 128), tmp_path)
    saved = cv2.imread(str(r.gradcam_image_path))
    assert saved.shape[:2] == (768, 1024)        # 긴 변 1024 로 줄여서 저장, 비율 유지


# 히트맵이 AI 같은 부분을 표시
def test_heatmap_marks_ai_like_region(session, tmp_path):
    # 가운데 영역 왼쪽은 어둡게(가짜 모델 기준 AI 쪽), 오른쪽은 밝게(실사 쪽) → 히트맵 왼쪽이 더 빨개야 함
    rgb = _img(256, 256, 128)
    rgb[:, :128] = 0
    rgb[:, 128:] = 255
    r = _run(session, rgb, tmp_path)
    bgr = cv2.imread(str(r.gradcam_image_path)).astype(np.int32)
    red_minus_blue = bgr[..., 2] - bgr[..., 0]
    assert red_minus_blue[40:216, 20:100].mean() > red_minus_blue[40:216, 156:236].mean()


# patch_map 출력이 없는 모델도 동작
def test_model_without_patch_map_still_works(tmp_path):
    session = s3.load_model(_fake_model(tmp_path / "no_patch.onnx", with_patch_map=False))
    r = _run(session, _img(400, 400, 200), tmp_path)
    assert r.gradcam_image_path.exists() and 0.0 <= r.dl_human_prob <= 1.0


# 히트맵 저장이 실패해도 분석은 계속됨
def test_heatmap_failure_does_not_stop_analysis(session, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("히트맵 오류")
    monkeypatch.setattr(s3, "write_heatmap", boom)
    r = _run(session, _img(300, 300, 200), tmp_path)
    assert r.gradcam_image_path.exists()          # 원본만이라도 저장됨
