# Stage 1(EXIF·C2PA 메타데이터) 판정 테스트
# 1. Pillow 로 메모리에서 이미지를 만들어 Stage 0 과 똑같이 (raw_bytes, exif_bytes, mime) 로 넘김 → 실제 호출 경로와 같은 조건
# 2. -1 / 0 / +1 규칙, 단어 경계 오탐 방지, 깨진 입력 무예외, c2pa 미설치 동작을 확인
# 3. 실행: backend 폴더에서 python -m pytest tests/test_stage1_metadata.py
import io
import json
import struct
import sys
import time
import zlib

import numpy as np
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from app.pipeline import stage1_metadata as s1
from app.pipeline.stage1_metadata import (
    DETAIL_C2PA_PRESENT,
    DETAIL_CREDIT_AI_EDIT,
    DETAIL_CREDIT_AI_EDIT_CAMERA,
    DETAIL_EDITING,
    DETAIL_EDITING_CAMERA,
    DETAIL_IPTC_AI_COMPOSITE,
    DETAIL_MENTION,
    DETAIL_WEAK_CONFLICT,
    DETAIL_NEUTRAL,
    DETAIL_PARSE_ERROR,
    DETAIL_SAMSUNG_EDIT,
    META_AI_SIGNATURE,
    META_CAMERA,
    META_NEUTRAL,
    SCORE_DELTA,
    _judge_c2pa,
    analyze_metadata,
)

# Exif IFD 태그 번호
# 1. 노출 정보(ExposureTime·ISO)·UserComment 는 IFD0 이 아니라 이 IFD 안에 넣어야 실제 카메라 파일과 같음
EXIF_IFD = 0x8769


# 테스트용 무작위 픽셀 이미지 만들기
# 1. 시드 고정(0) → 매번 같은 이미지라 결과가 흔들리지 않음
def _pixels() -> Image.Image:
    rng = np.random.default_rng(0)
    return Image.fromarray((rng.random((32, 48, 3)) * 255).astype("uint8"))


# 메타데이터를 넣은 JPEG 만들기
# 1. ifd0 = Make·Model·Software 등 / sub = Exif IFD(0x8769) 안 노출 정보 → 실제 카메라 파일과 같은 위치에 넣음
# 2. 둘 다 없으면 EXIF 없이 저장 → '메타데이터 없음' 상황
def _jpeg(ifd0: dict | None = None, sub: dict | None = None) -> bytes:
    exif = Image.Exif()
    for k, v in (ifd0 or {}).items():
        exif[k] = v
    if sub:
        ifd = exif.get_ifd(EXIF_IFD)
        for k, v in sub.items():
            ifd[k] = v
    buf = io.BytesIO()
    if ifd0 or sub:
        _pixels().save(buf, format="JPEG", exif=exif.tobytes())
    else:
        _pixels().save(buf, format="JPEG")
    return buf.getvalue()


# 텍스트 청크를 넣은 PNG 만들기
# 1. PngInfo.add_text → tEXt 청크가 IDAT(이미지 데이터) 앞에 들어감
def _png(texts: dict[str, str] | None = None) -> bytes:
    info = PngInfo()
    for k, v in (texts or {}).items():
        info.add_text(k, v)
    buf = io.BytesIO()
    _pixels().save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


# Stage 0 과 같은 방식으로 Stage 1 호출
# 1. Pillow 가 읽은 info['exif'] 를 exif_bytes 로 넘김 → orchestrator 실제 호출 조건과 같음
def _run(raw: bytes, mime: str):
    exif_bytes = Image.open(io.BytesIO(raw)).info.get("exif")
    return analyze_metadata(raw, exif_bytes, mime)


# 1번: 메타데이터 없음 → 중립 확인
# 1. EXIF·텍스트·C2PA 모두 없는 JPEG → 0점, 기존 중립 문구 (SNS 재전송 사진 감점 금지)
def test_no_metadata_is_neutral():
    r = _run(_jpeg(), "image/jpeg")
    assert r.status_code == META_NEUTRAL
    assert r.score_delta == 0
    assert r.detail == DETAIL_NEUTRAL
    assert r.ai_tag_found is None


# 2번: 카메라 EXIF → +1 확인
# 1. Make·Model + ExposureTime·ISO(Exif IFD) → +1, '카메라 촬영 정보 확인 (Apple iPhone 15 Pro)'
def test_camera_exif_is_plus_one():
    r = _run(_jpeg({271: "Apple", 272: "iPhone 15 Pro"}, {0x829A: 1 / 120, 0x8827: 100}), "image/jpeg")
    assert r.status_code == META_CAMERA
    assert r.score_delta == SCORE_DELTA[META_CAMERA]
    assert r.detail == "카메라 촬영 정보 확인 (Apple iPhone 15 Pro)"
    assert (r.camera_make, r.camera_model) == ("Apple", "iPhone 15 Pro")


# 3번: Make·Model 만 → 중립 확인
# 1. 노출 정보가 없으면 카메라 근거로 보지 않음 → 0 (camera_make 는 채워짐)
def test_make_model_only_is_neutral():
    r = _run(_jpeg({271: "Canon", 272: "Canon EOS R5"}), "image/jpeg")
    assert r.status_code == META_NEUTRAL
    assert r.camera_make == "Canon"


# 4번: 편집 프로그램 흔적 → 중립 + 편집 문구 확인
# 1. Software='Adobe Photoshop 25.0' → 0점, detail 에만 '편집 프로그램 사용 흔적'
def test_photoshop_is_neutral_with_detail():
    r = _run(_jpeg({305: "Adobe Photoshop 25.0"}), "image/jpeg")
    assert r.status_code == META_NEUTRAL
    assert r.score_delta == 0
    assert r.detail == DETAIL_EDITING
    assert r.software == "Adobe Photoshop 25.0"


# 카메라 EXIF + 편집 프로그램 공통 입력 (Make·Model·노출 = +1 조건)
_CAMERA = {271: "Canon", 272: "Canon EOS REBEL T3"}
_EXPOSURE = {0x829A: 1 / 125, 0x8827: 200}


# 4-1번: 카메라 EXIF + 편집 프로그램 → +1 대신 중립 + "카메라 정보는 있지만 가점하지 않음"
# 1. Lightroom 으로 다시 저장한 사진은 카메라 EXIF 가 남아도 촬영 원본이 아님 → 0점, camera_make 는 그대로 채워짐
def test_camera_with_editing_software_is_neutral():
    r = _run(_jpeg({**_CAMERA, 305: "Adobe Photoshop Lightroom"}, _EXPOSURE), "image/jpeg")
    assert (r.status_code, r.score_delta, r.detail) == (META_NEUTRAL, 0, DETAIL_EDITING_CAMERA)
    assert r.camera_make == "Canon"


# 4-2번: 카메라 EXIF + 펌웨어 Software → 지금처럼 +1
# 1. 편집 단어가 없는 기기 펌웨어 이름(Galaxy S8)은 +1 을 막지 않음
def test_camera_with_firmware_software_is_plus_one():
    r = _run(_jpeg({**_CAMERA, 305: "G950FXXU1AQL5"}, _EXPOSURE), "image/jpeg")
    assert r.status_code == META_CAMERA
    assert r.detail == "카메라 촬영 정보 확인 (Canon EOS REBEL T3)"


# 4-3번: 카메라 EXIF + 편집 단어 + 강한 AI 키워드 → 지금처럼 -1 (-1 우선)
def test_camera_with_editing_and_strong_ai_is_minus_one():
    r = _run(_jpeg({**_CAMERA, 305: "Adobe Photoshop Midjourney"}, _EXPOSURE), "image/jpeg")
    assert (r.status_code, r.ai_tag_found) == (META_AI_SIGNATURE, "Midjourney")


# 4-4번: 카메라 EXIF + 편집 단어 + 약한 AI 키워드 → 지금처럼 0 + "같은 단어" 문구 (약한 키워드 충돌이 편집 문구보다 먼저)
# 1. "Adobe Photoshop Firefly" 는 강한 "adobe firefly" 에 안 걸리고 약한 "firefly" 만 걸림
def test_camera_with_editing_and_weak_ai_keeps_conflict_detail():
    r = _run(_jpeg({**_CAMERA, 305: "Adobe Photoshop Firefly"}, _EXPOSURE), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_WEAK_CONFLICT)


# 4-5번: C2PA 카메라 서명 + EXIF 편집 프로그램 → 지금처럼 +1 (C2PA 서명 경로는 바꾸지 않음)
def test_c2pa_camera_with_editing_software_is_plus_one(monkeypatch):
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", _store("digitalCapture")))
    r = _run(_jpeg({**_CAMERA, 305: "Adobe Photoshop Lightroom"}, _EXPOSURE), "image/jpeg")
    assert (r.status_code, r.detail) == (META_CAMERA, "C2PA 서명: 카메라 촬영 원본")


# 4-6번: 카메라 EXIF + 편집 프로그램 + 설명 칸 AI 언급 → 0 + 편집 문구 (편집 흔적이 언급보다 먼저)
def test_camera_with_editing_wins_over_mention():
    r = _run(_jpeg({**_CAMERA, 305: "Adobe Photoshop Lightroom", 270: "inspired by Midjourney art"}, _EXPOSURE), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_EDITING_CAMERA)


# 카메라 EXIF + 편집 Software 를 eXIf 청크로 넣은 PNG 만들기 (4-7·4-8 공통)
def _png_camera_editing() -> bytes:
    exif = Image.Exif()
    for k, v in {**_CAMERA, 305: "Adobe Photoshop Lightroom"}.items():
        exif[k] = v
    ifd = exif.get_ifd(EXIF_IFD)
    for k, v in _EXPOSURE.items():
        ifd[k] = v
    buf = io.BytesIO()
    _pixels().save(buf, format="PNG", exif=exif.tobytes())
    return buf.getvalue()


# 4-7번: PNG eXIf 의 카메라 EXIF + 편집 프로그램 → JPEG 과 같이 0 + "카메라 정보는 있지만 가점하지 않음"
def test_png_exif_camera_with_editing_is_neutral():
    r = _run(_png_camera_editing(), "image/png")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_EDITING_CAMERA)


# 4-8번: 같은 PNG 에서 IEND 를 자름 → 파싱 오류 문구가 편집 문구보다 먼저 (점수는 같은 0)
def test_png_exif_camera_with_editing_and_parse_error():
    raw = _png_camera_editing()
    assert raw.endswith(b"IEND\xaeB`\x82")
    r = _run(raw[:-12], "image/png")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_PARSE_ERROR)


# 4-9번: C2PA 정보는 있지만 카메라 서명이 아님 + 카메라 EXIF + 편집 프로그램 → 0 + "카메라 정보는 있지만 가점하지 않음"
# 1. compositeCapture 는 AI 도 digitalCapture 도 아님 → C2PA 는 "정보 있음"(중립), +1 은 EXIF 경로에서만 나올 수 있음
def test_c2pa_present_camera_with_editing_is_neutral(monkeypatch):
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", _store("compositeCapture")))
    r = _run(_jpeg({**_CAMERA, 305: "Adobe Photoshop Lightroom"}, _EXPOSURE), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_EDITING_CAMERA)


# 5번: Software 의 AI 도구 이름 → -1 확인
# 1. 'Midjourney v6' → -1, ai_tag_found='Midjourney', score_delta=-15
def test_midjourney_software_is_minus_one():
    r = _run(_jpeg({305: "Midjourney v6"}), "image/jpeg")
    assert r.status_code == META_AI_SIGNATURE
    assert r.score_delta == SCORE_DELTA[META_AI_SIGNATURE]
    assert r.ai_tag_found == "Midjourney"
    assert r.detail == "AI 생성 도구 흔적 발견 (Midjourney)"


# -1 우선 규칙 확인
# 1. 카메라 EXIF(+1 조건)와 Software='DALL-E 3'(-1 조건)이 같이 있으면 → -1
def test_ai_wins_over_camera():
    r = _run(_jpeg({271: "Apple", 272: "iPhone", 305: "DALL-E 3"}, {0x829A: 1 / 60, 0x8827: 200}), "image/jpeg")
    assert r.status_code == META_AI_SIGNATURE
    assert r.ai_tag_found == "DALL-E"


# 6번: EXIF 없는 PNG parameters 청크의 키워드 → -1 확인
# 1. 'stable diffusion' 키워드만 있고 Steps:/Sampler: 구조는 없음 → 키워드 판정만으로 -1
def test_png_parameters_keyword_is_minus_one():
    raw = _png({"parameters": "a cat, Model: stable diffusion v1.5"})
    r = _run(raw, "image/png")
    assert r.status_code == META_AI_SIGNATURE
    assert r.ai_tag_found == "Stable Diffusion"


# 키워드 없는 A1111 parameters → -1 확인
# 1. 'Steps:' + 'Sampler:' 구조만으로 Stable Diffusion 으로 판정 (실제 A1111 파일 형식)
def test_png_a1111_structure_without_keyword():
    raw = _png({"parameters": "a cat\nNegative prompt: blurry\nSteps: 30, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 1"})
    r = _run(raw, "image/png")
    assert r.status_code == META_AI_SIGNATURE
    assert r.ai_tag_found == "Stable Diffusion"


# ComfyUI prompt/workflow JSON → -1 확인
# 1. class_type 이 든 prompt JSON, nodes 가 든 workflow JSON → ComfyUI
def test_png_comfyui_workflow_json():
    prompt = {"3": {"class_type": "KSampler", "inputs": {"seed": 1}}, "4": {"class_type": "CheckpointLoaderSimple", "inputs": {}}}
    workflow = {"last_node_id": 4, "nodes": [{"id": 3, "type": "KSampler"}]}
    r = _run(_png({"prompt": json.dumps(prompt), "workflow": json.dumps(workflow)}), "image/png")
    assert r.status_code == META_AI_SIGNATURE
    assert r.ai_tag_found == "ComfyUI"


# IDAT 뒤에 있는 텍스트 청크 → -1 확인
# 1. tEXt 청크를 CRC 계산해서 IEND 바로 앞에 끼워 넣음 → 헤더만 읽는 img.info 에는 안 보이는 위치
# 2. Stage 1 이 PNG 청크를 IEND 까지 직접 읽어서 Stable Diffusion 으로 판정해야 함
def test_png_text_chunk_after_idat():
    raw = _png()
    chunk_data = b"parameters\x00Steps: 20, Sampler: Euler a, Model: sd_xl"
    chunk = struct.pack(">I", len(chunk_data)) + b"tEXt" + chunk_data + struct.pack(">I", zlib.crc32(b"tEXt" + chunk_data))
    iend = raw.rindex(b"IEND") - 4  # IEND 길이 필드부터
    assert raw.index(b"IDAT") < iend
    late = raw[:iend] + chunk + raw[iend:]

    assert "parameters" not in Image.open(io.BytesIO(late)).info  # 헤더만 읽으면 안 보이는 위치
    r = _run(late, "image/png")
    assert r.status_code == META_AI_SIGNATURE
    assert r.ai_tag_found == "Stable Diffusion"


# XMP 안 IPTC DigitalSourceType → -1 확인
# 1. 속성 형태 Iptc4xmpExt:DigitalSourceType="…compositeWithTrainedAlgorithmicMedia" → IPTC 전용 판정으로 -1
# 2. compositeWith… 만 있으면 detail 은 "AI 합성·편집 이미지"
# 3. raw_tags 에는 XMP 원문이 들어가지 않음 (GPS 등 개인정보 보호)
def test_png_xmp_digital_source_type():
    xmp = '<x:xmpmeta><rdf:Description Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia"/></x:xmpmeta>'
    r = _run(_png({"XML:com.adobe.xmp": xmp}), "image/png")
    assert r.status_code == META_AI_SIGNATURE
    assert r.detail == "IPTC 표시: AI 합성·편집 이미지"
    assert r.ai_tag_found == "compositeWithTrainedAlgorithmicMedia"
    assert not any("xmp" in k.lower() and "creatortool" not in k.lower() for k in r.raw_tags)


# 7번: 다른 단어 안의 flux 오탐 방지 확인
# 1. 'fluxcapacitor', 'Influx', 'Reflux' → 단어 경계 비교라서 중립
@pytest.mark.parametrize("software", ["fluxcapacitor 1.0", "Influx Editor", "Reflux"])
def test_flux_word_boundary(software):
    r = _run(_jpeg({305: software}), "image/jpeg")
    assert r.status_code == META_NEUTRAL
    assert r.ai_tag_found is None


# 단독 단어 FLUX 는 찾는지 확인
# 1. PNG Software='FLUX'(약한 키워드 단독, 카메라 정보 없음) → -1 / 'FLUX.1 [dev]'(강한 키워드) → -1
@pytest.mark.parametrize("software", ["FLUX", "FLUX.1 [dev]"])
def test_flux_alone_is_detected(software):
    r = _run(_png({"Software": software}), "image/png")
    assert r.status_code == META_AI_SIGNATURE
    assert r.ai_tag_found == "FLUX"


# 8번: 깨진 입력 → 예외 없이 중립 확인
# 1. 이미지가 아닌 바이트·빈 바이트·잘린 PNG·깨진 exif_bytes → 모두 0점
# 2. raw=None 이면 정상 JPEG + 깨진 EXIF 조합
@pytest.mark.filterwarnings("ignore:Corrupt EXIF data")
@pytest.mark.parametrize(
    "raw, exif_bytes, mime",
    [
        (b"not an image at all", None, "image/jpeg"),
        (b"", None, "image/png"),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 30, None, "image/png"),
        (None, b"Exif\x00\x00garbage", "image/jpeg"),  # 정상 이미지 + 깨진 EXIF
        (b"\xff\xd8\xff\xe1garbage", b"MM\x00*\xff\xff\xff\xff", "image/jpeg"),
    ],
)
def test_broken_inputs_never_raise(raw, exif_bytes, mime):
    if raw is None:
        raw = _jpeg()
    r = analyze_metadata(raw, exif_bytes, mime)
    assert r.status_code == META_NEUTRAL
    assert r.score_delta == 0
    assert r.detail in (DETAIL_PARSE_ERROR, DETAIL_NEUTRAL)


# 깨진 raw_bytes 의 detail 확인
# 1. Pillow 가 못 여는 파일 → '메타데이터를 읽지 못함 (중립 처리)'
def test_broken_raw_bytes_reports_parse_error():
    r = analyze_metadata(b"not an image", None, "image/jpeg")
    assert r.detail == DETAIL_PARSE_ERROR


# 테스트용 C2PA store 만들기 (Reader.json() 형식)
# 1. active 매니페스트 1개 + c2pa.actions.v2 의 digitalSourceType 하나
# 2. validation_status 를 주면 서명 검증 결과로 넣음
def _store(source: str, validation_status: list | None = None) -> dict:
    store = {
        "active_manifest": "urn:m1",
        "manifests": {
            "urn:m1": {
                "claim_generator_info": [{"name": "ChatGPT"}],
                "assertions": [
                    {
                        "label": "c2pa.actions.v2",
                        "data": {"actions": [{"action": "c2pa.created", "digitalSourceType": f"http://cv.iptc.org/newscodes/digitalsourcetype/{source}"}]},
                    }
                ],
            }
        },
    }
    if validation_status is not None:
        store["validation_status"] = validation_status
    return store


# C2PA 서명 실패 코드 예시
# 1. 신뢰 관련이 아닌 실패 코드 → "서명 실패" 로 세짐
_BAD_SIG = [{"code": "claimSignature.mismatch", "explanation": "signature mismatch"}]


# 9번: C2PA AI 표시 → -1 확인
# 1. trainedAlgorithmicMedia·compositeWithTrainedAlgorithmicMedia → -1
# 2. 서명이 깨져도 AI 표시는 -1 유지
def test_judge_c2pa_ai():
    assert _judge_c2pa(_store("trainedAlgorithmicMedia"))[0] == META_AI_SIGNATURE
    assert _judge_c2pa(_store("compositeWithTrainedAlgorithmicMedia"))[0] == META_AI_SIGNATURE
    # 서명이 깨져도 AI 표시는 -1 유지
    assert _judge_c2pa(_store("trainedAlgorithmicMedia", _BAD_SIG))[0] == META_AI_SIGNATURE


# 9번: C2PA digitalCapture → +1 확인
# 1. 검증 오류 없음 → +1, 'C2PA 서명: 카메라 촬영 원본'
def test_judge_c2pa_camera():
    assert _judge_c2pa(_store("digitalCapture")) == (META_CAMERA, "C2PA 서명: 카메라 촬영 원본")


# _judge_c2pa 입력 형식 확인
# 1. store 가 아닌 단일 매니페스트 dict 도 판정함
# 2. 이상한 값·빈 dict → 예외 없이 0 + 'C2PA 정보 있음'
def test_judge_c2pa_single_manifest_and_garbage():
    single = _store("digitalCapture")["manifests"]["urn:m1"]
    assert _judge_c2pa(single)[0] == META_CAMERA
    assert _judge_c2pa({"assertions": "weird"}) == (META_NEUTRAL, DETAIL_C2PA_PRESENT)
    assert _judge_c2pa({}) == (META_NEUTRAL, DETAIL_C2PA_PRESENT)


# C2PA AI 판정이 analyze_metadata 결과까지 이어지는지 확인
# 1. _read_c2pa 를 가짜 store 로 바꿈 → 카메라 EXIF 가 있어도 -1, ai_tag_found='OpenAI', has_c2pa=True
def test_c2pa_ai_store_flows_into_result(monkeypatch):
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", _store("trainedAlgorithmicMedia")))
    r = _run(_jpeg({271: "Apple", 272: "iPhone"}, {0x829A: 1 / 60}), "image/jpeg")
    assert r.status_code == META_AI_SIGNATURE
    assert r.has_c2pa is True
    assert r.ai_tag_found == "OpenAI"
    assert r.detail == "C2PA 서명: AI 생성 이미지로 표시됨 (OpenAI)"


# 10번: c2pa 패키지가 없을 때 확인
# 1. sys.modules['c2pa']=None → import 가 ImportError (미설치 PC 흉내) → ('none', None)
# 2. 예외 없이 has_c2pa=False, 나머지 EXIF 판정은 그대로 동작
def test_without_c2pa_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "c2pa", None)  # import c2pa → ImportError
    assert s1._read_c2pa(_jpeg(), "image/jpeg") == ("none", None)
    r = _run(_jpeg({305: "Midjourney"}), "image/jpeg")
    assert r.status_code == META_AI_SIGNATURE
    assert r.has_c2pa is False
    r = _run(_jpeg(), "image/jpeg")
    assert r.status_code == META_NEUTRAL


# 실제 c2pa 패키지로 매니페스트 없는 이미지 확인
# 1. JPEG·PNG·깨진 바이트 → 조용히 ('none', None) (패키지 없으면 이 테스트는 건너뜀)
# 2. 서명된 실제 C2PA 파일로 Reader→JSON→판정을 잇는 테스트는 아직 없음 (알려진 한계, 샘플 파일 필요)
def test_real_c2pa_reader_no_manifest():
    pytest.importorskip("c2pa")
    for raw, mime in [(_jpeg(), "image/jpeg"), (_png(), "image/png"), (b"garbage", "image/jpeg")]:
        assert s1._read_c2pa(raw, mime) == ("none", None)


# raw_tags allowlist·개인정보·길이 확인
# 1. 입력 JPEG 에 GPS IFD·작성자·저작권·일련번호·소유자 이름·UserComment·MakerNote 를 실제로 넣음 (다시 읽어서 GPS 가 들어 있는지도 확인)
# 2. raw_tags 에는 allowlist(Make·Model·Software·LensModel·DateTimeOriginal·ExposureTime·ISO·FNumber·FocalLength)만 남아야 함
# 3. 값은 200자 이하
def test_raw_tags_allowlist_and_privacy():
    exif = Image.Exif()
    exif[271] = "Canon"
    exif[272] = "Canon EOS R5"
    exif[305] = "v" * 500
    exif[0x013B] = "Hong Gildong"          # Artist
    exif[0x8298] = "(c) Hong Gildong"      # Copyright
    gps = exif.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = (37.0, 30.0, 0.0)
    gps[3] = "E"
    gps[4] = (127.0, 0.0, 0.0)
    sub = exif.get_ifd(EXIF_IFD)
    sub[0x829A] = 1 / 250
    sub[0x8827] = 100
    sub[0x829D] = 2.8
    sub[0xA434] = "RF24-70mm F2.8"
    sub[0xA430] = "Owner Name"            # CameraOwnerName
    sub[0xA431] = "SN123456"              # BodySerialNumber
    sub[0x927C] = b"\x01\x02binary makernote"
    sub[0x9286] = b"ASCII\x00\x00\x00private comment"
    buf = io.BytesIO()
    _pixels().save(buf, format="JPEG", exif=exif.tobytes())
    raw = buf.getvalue()
    assert Image.open(io.BytesIO(raw)).getexif().get_ifd(0x8825), "입력에 GPS 가 실제로 들어 있어야 함"

    r = _run(raw, "image/jpeg")
    assert r.status_code == META_CAMERA
    allowed = {"exif:Make", "exif:Model", "exif:Software", "exif:LensModel", "exif:DateTimeOriginal",
               "exif:ExposureTime", "exif:ISOSpeedRatings", "exif:FNumber", "exif:FocalLength"}
    assert set(r.raw_tags) <= allowed, set(r.raw_tags) - allowed
    joined = " ".join(f"{k}={v}" for k, v in r.raw_tags.items()).lower()
    for secret in ("gps", "hong", "owner", "sn123456", "private comment", "makernote", "37.0"):
        assert secret not in joined, secret
    assert all(len(v) <= 200 for v in r.raw_tags.values())
    assert r.raw_tags["exif:LensModel"] == "RF24-70mm F2.8"


# 점수표·상수 값 확인
# 1. 팀에서 SCORE_DELTA 를 바꾸면 이 테스트도 같이 바꿔야 함 → 실수로 바뀌는 것 방지
def test_score_delta_table():
    assert SCORE_DELTA == {META_AI_SIGNATURE: -15, META_NEUTRAL: 0, META_CAMERA: 5}
    assert (META_AI_SIGNATURE, META_NEUTRAL, META_CAMERA) == (-1, 0, 1)


# ── C2PA ingredient 체인 · 서명 상태 구분 ──────────────────
# C2PA 테스트 공통 값
# 1. IPTC digitalSourceType URL 앞부분 / 신뢰 목록 미설치로 나오는 untrusted 코드 / Gemini 의 생성기 이름
_IPTC = "http://cv.iptc.org/newscodes/digitalsourcetype/"
_UNTRUSTED = {"code": "signingCredential.untrusted", "explanation": "signing certificate untrusted"}
_GOOGLE = [{"name": "Google C2PA Core Generator Library", "version": "1030375795:1030375795"}]


# 테스트용 C2PA 매니페스트 하나 만들기
# 1. actions = (action, digitalSourceType 또는 None) 목록 → c2pa.actions.v2 assertion
# 2. parent 를 주면 ingredients 에 relationship 으로 연결 (기본 parentOf)
def _m(actions: list[tuple[str, str | None]], parent: str | None = None, relationship: str = "parentOf", gen=None) -> dict:
    m = {
        "claim_generator_info": gen if gen is not None else _GOOGLE,
        "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [
            {"action": a, **({"digitalSourceType": _IPTC + d} if d else {})} for a, d in actions
        ]}}],
    }
    if parent:
        m["ingredients"] = [{"format": "image/jpeg", "relationship": relationship, "active_manifest": parent}]
    return m


# 실제 Gemini 이미지 구조(c2pa-python 0.39.0 으로 읽은 것)를 흉내 낸 가짜 데이터 (5단 체인)
# 1. active 는 'composite' 만 → AI 표시는 이전 단계(parentOf)에만 있음
# 2. validation_state=Valid, validation_status 는 untrusted 5개(신뢰 목록 미설치)
def _gemini_store() -> dict:
    return {
        "active_manifest": "urn:5",
        "manifests": {
            "urn:1": _m([("c2pa.created", "trainedAlgorithmicMedia")]),
            "urn:2": _m([("c2pa.opened", None), ("c2pa.edited", "trainedAlgorithmicMedia")], "urn:1"),
            "urn:3": _m([("c2pa.opened", None), ("c2pa.resized", "compositeWithTrainedAlgorithmicMedia")], "urn:2"),
            "urn:4": _m([("c2pa.opened", None), ("c2pa.edited", "trainedAlgorithmicMedia")], "urn:3"),
            "urn:5": _m([("c2pa.opened", None), ("c2pa.edited", "composite"), ("c2pa.converted", None)], "urn:4"),
        },
        "validation_state": "Valid",
        "validation_status": [_UNTRUSTED] * 5,
        "validation_results": {"activeManifest": {
            "failure": [_UNTRUSTED],
            "informational": [{"code": "signingCredential.ocsp.skipped"}, {"code": "timeStamp.untrusted"}],
            "success": [{"code": "claimSignature.validated"}],
        }},
    }


# Gemini 5단 체인 → -1 확인
# 1. _judge_c2pa 직접 호출 → -1, '(Google)', '검증 실패' 문구 없음
# 2. analyze_metadata 경로 → ai_tag_found='Google', has_c2pa=True
def test_gemini_chain_is_minus_one(monkeypatch):
    code, detail = _judge_c2pa(_gemini_store())
    assert code == META_AI_SIGNATURE
    assert detail == "C2PA 서명: AI 생성 이미지로 표시됨 (Google)"
    assert "검증 실패" not in detail

    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", _gemini_store()))
    r = _run(_png(), "image/png")
    assert r.status_code == META_AI_SIGNATURE
    assert r.ai_tag_found == "Google"
    assert r.has_c2pa is True
    assert "검증 실패" not in r.detail


# 이상한 ingredient 체인에서도 끝나는지 확인
# 1. 서로를 가리키는 순환, 없는 매니페스트를 가리키는 ingredient → 예외 없이 중립
# 2. 100단 체인도 끝나고, 깊이 16 안에 있는 AI 표시는 찾음
def test_chain_cycle_and_missing_manifest_terminate():
    cycle = {
        "active_manifest": "urn:a",
        "manifests": {
            "urn:a": _m([("c2pa.edited", "composite")], "urn:b"),
            "urn:b": _m([("c2pa.edited", "composite")], "urn:a"),
        },
    }
    assert _judge_c2pa(cycle) == (META_NEUTRAL, DETAIL_C2PA_PRESENT)

    missing = {"active_manifest": "urn:a", "manifests": {"urn:a": _m([("c2pa.edited", "composite")], "urn:nope")}}
    assert _judge_c2pa(missing) == (META_NEUTRAL, DETAIL_C2PA_PRESENT)

    # 아주 긴 체인(깊이 16 초과)에서도 끝나고, 16단계 안의 AI 표시는 찾음
    long_chain = {"active_manifest": "urn:0", "manifests": {}}
    for i in range(100):
        long_chain["manifests"][f"urn:{i}"] = _m([("c2pa.edited", "composite")], f"urn:{i + 1}")
    assert _judge_c2pa(long_chain)[0] == META_NEUTRAL
    long_chain["manifests"]["urn:10"] = _m([("c2pa.created", "trainedAlgorithmicMedia")])
    assert _judge_c2pa(long_chain)[0] == META_AI_SIGNATURE


# inputTo 로만 연결된 AI 매니페스트 → -1 아님 확인
# 1. inputTo 는 참고 자료라서 따라가지 않음
def test_input_to_ingredient_is_not_followed():
    store = {
        "active_manifest": "urn:a",
        "manifests": {
            "urn:a": _m([("c2pa.edited", "composite")], "urn:ai", relationship="inputTo"),
            "urn:ai": _m([("c2pa.created", "trainedAlgorithmicMedia")]),
        },
    }
    assert _judge_c2pa(store)[0] != META_AI_SIGNATURE


# componentOf 로 연결된 AI 매니페스트 → -1 확인
# 1. 합성 재료가 AI 면 결과물도 AI 표시, 회사 이름은 그 매니페스트 기준(Adobe)
def test_component_of_ingredient_is_followed():
    store = {
        "active_manifest": "urn:a",
        "manifests": {
            "urn:a": _m([("c2pa.edited", "composite")], "urn:ai", relationship="componentOf"),
            "urn:ai": _m([("c2pa.created", "trainedAlgorithmicMedia")], gen=[{"name": "Adobe Firefly"}]),
        },
    }
    assert _judge_c2pa(store) == (META_AI_SIGNATURE, "C2PA 서명: AI 생성 이미지로 표시됨 (Adobe)")


# digitalCapture + untrusted 만 → +1 확인
# 1. 신뢰 목록이 없어서 생기는 코드는 실패로 세지 않음 → '(인증서 신뢰 목록 미확인)' 문구
def test_capture_with_untrusted_only_is_plus_one():
    store = _store("digitalCapture", [_UNTRUSTED])
    store["validation_state"] = "Valid"
    assert _judge_c2pa(store) == (META_CAMERA, "C2PA 서명: 카메라 촬영 원본 (인증서 신뢰 목록 미확인)")


# digitalCapture + claimSignature.mismatch → 0 확인
# 1. validation_results.activeManifest.failure 의 실패 코드도 봄 → '검증 실패' 문구
def test_capture_with_mismatch_is_neutral():
    store = _store("digitalCapture", [_UNTRUSTED])
    store["validation_results"] = {"activeManifest": {"failure": [{"code": "claimSignature.mismatch"}]}}
    code, detail = _judge_c2pa(store)
    assert code == META_NEUTRAL
    assert detail == "C2PA 서명 검증 실패 (중립 처리)"


# validation_state=Invalid 여도 AI 표시는 -1 확인
# 1. AI 표시는 신뢰·서명 상태와 무관하게 강한 증거로 봄
def test_invalid_state_with_ai_is_still_minus_one():
    store = _gemini_store()
    store["validation_state"] = "Invalid"
    store["validation_status"] = [{"code": "assertion.dataHash.mismatch"}]
    assert _judge_c2pa(store)[0] == META_AI_SIGNATURE


# 'C2PA 정보 있음' 문구 우선순위 확인
# 1. 다른 근거가 없으면 'C2PA 정보 있음'
# 2. 편집 흔적·카메라 EXIF 가 있으면 그쪽 문구·판정이 우선
def test_c2pa_present_only_yields_to_exif(monkeypatch):
    plain = {"active_manifest": "urn:a", "manifests": {"urn:a": _m([("c2pa.edited", "composite")])}}
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", plain))
    assert _run(_jpeg(), "image/jpeg").detail == DETAIL_C2PA_PRESENT
    assert _run(_jpeg({305: "Adobe Photoshop 25.0"}), "image/jpeg").detail == DETAIL_EDITING
    r = _run(_jpeg({271: "samsung", 272: "SM-G996N"}, {0x829A: 1 / 100}), "image/jpeg")
    assert r.status_code == META_CAMERA
    assert r.detail == "카메라 촬영 정보 확인 (samsung SM-G996N)"


# 회사 이름 표 동작 확인
# 1. 표에 없는 생성기 이름 → 'C2PA'
# 2. 'metadata' 안의 meta 는 Meta 로 오탐하지 않고, 'Meta AI' 는 Meta
def test_unknown_vendor_falls_back_to_c2pa():
    store = {"active_manifest": "urn:a", "manifests": {"urn:a": _m([("c2pa.created", "trainedAlgorithmicMedia")], gen=[{"name": "Some Tool"}])}}
    assert _judge_c2pa(store)[1] == "C2PA 서명: AI 생성 이미지로 표시됨 (C2PA)"
    assert s1._judge_c2pa_store(store)[2] == "C2PA"
    # "metadata" 안의 meta 는 Meta 로 오탐하지 않음
    assert s1._vendor_name({"claim_generator": "metadata-writer/1.0"}) == "C2PA"
    assert s1._vendor_name({"claim_generator": "Meta AI Imagine"}) == "Meta"


# C2PA 서명 실패면 EXIF 카메라 +1 을 막는지 확인
# 1. Invalid + dataHash.mismatch → 카메라 EXIF 가 있어도 0, '검증 실패' 문구
# 2. untrusted 만 있으면 → EXIF +1 그대로 허용
def test_c2pa_signature_failure_blocks_exif_camera(monkeypatch):
    camera_jpeg = _jpeg({271: "samsung", 272: "SM-G996N"}, {0x829A: 1 / 100, 0x8827: 50})
    plain = _m([("c2pa.edited", "composite")])

    bad = {"active_manifest": "urn:a", "manifests": {"urn:a": plain},
           "validation_state": "Invalid", "validation_status": [{"code": "assertion.dataHash.mismatch"}]}
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", bad))
    r = _run(camera_jpeg, "image/jpeg")
    assert r.status_code == META_NEUTRAL
    assert r.score_delta == 0
    assert r.detail == "C2PA 서명 검증 실패 (중립 처리)"

    untrusted = {"active_manifest": "urn:a", "manifests": {"urn:a": plain},
                 "validation_state": "Valid", "validation_status": [_UNTRUSTED]}
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", untrusted))
    r = _run(camera_jpeg, "image/jpeg")
    assert r.status_code == META_CAMERA
    assert r.detail == "카메라 촬영 정보 확인 (samsung SM-G996N)"


# XMP 요소 형태 IPTC DigitalSourceType (JPEG) → 키워드보다 우선해서 -1 확인
# 1. <Iptc4xmpExt:DigitalSourceType>URL</…> 형태를 JPEG XMP(img.info["xmp"])에 넣음
# 2. 같은 XMP 에 Midjourney 글자가 있어도 detail 은 "IPTC 표시: AI 생성 이미지"
# 3. digitalCapture 값은 +1 근거로 쓰지 않음 → 중립
def test_jpeg_xmp_iptc_element_wins_over_keyword():
    # IPTC DigitalSourceType 요소가 든 XMP 를 넣은 JPEG 만들기
    # 1. source = IPTC 값 이름, extra = 같은 XMP 에 덧붙일 다른 요소
    def jpeg_with_xmp(source: str, extra: str = "") -> bytes:
        xmp = (
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">'
            f"<Iptc4xmpExt:DigitalSourceType>{_IPTC}{source}</Iptc4xmpExt:DigitalSourceType>{extra}"
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        )
        buf = io.BytesIO()
        _pixels().save(buf, format="JPEG", xmp=xmp.encode("utf-8"))
        return buf.getvalue()

    r = _run(jpeg_with_xmp("trainedAlgorithmicMedia", "<dc:creator>Midjourney</dc:creator>"), "image/jpeg")
    assert r.status_code == META_AI_SIGNATURE
    assert r.detail == "IPTC 표시: AI 생성 이미지"
    assert r.ai_tag_found == "trainedAlgorithmicMedia"

    r = _run(jpeg_with_xmp("digitalCapture"), "image/jpeg")
    assert r.status_code == META_NEUTRAL


# 새 AI 도구 키워드 확인
# 1. 강한 키워드 단어(ideogram·fooocus 등)와 묶은 형태(leonardo.ai·google imagen·gemini 2.5)는 Software 에서 -1
@pytest.mark.parametrize(
    "software, tool",
    [("Ideogram 2.0", "Ideogram"), ("Leonardo.Ai Phoenix", "Leonardo.Ai"), ("Fooocus 2.5", "Fooocus"),
     ("Google Imagen 3", "Imagen"), ("Gemini 2.5 Flash Image", "Gemini"), ("nijijourney v6", "Nijijourney")],
)
def test_new_ai_keywords_detected(software, tool):
    r = _run(_jpeg({305: software}), "image/jpeg")
    assert r.status_code == META_AI_SIGNATURE
    assert r.ai_tag_found == tool


# 새 키워드 오탐 방지 확인
# 1. 일반 문장(Leonardo da Vinci, 스페인어 imagen, 별자리 gemini, playground, krea 단독)과 다른 단어 속 grok → ImageDescription 에서 -1 아님
@pytest.mark.parametrize(
    "description",
    ["Leonardo da Vinci", "Imagen de la playa", "Gemini constellation", "Playground at sunset", "Krea", "grokking the code"],
)
def test_new_ai_keywords_no_false_positive(description):
    r = _run(_jpeg({270: description}), "image/jpeg")
    assert r.status_code == META_NEUTRAL
    assert r.ai_tag_found is None


# ── 검토 반영: 실사 오탐 (강한/약한 키워드) ──────────────────
# Canon 카메라 EXIF JPEG 만들기 (+1 조건을 갖춘 실사 사진 흉내)
# 1. Make·Model + ExposureTime·ISO 는 항상 넣음 → 다른 칸 때문에 -1 이 되지 않으면 +1
# 2. description(ImageDescription)·software·comment(JPEG COM 마커)·xmp 는 필요할 때만 넣음
def _canon_jpeg(description: str | None = None, comment: bytes | None = None, xmp: str | None = None, software: str | None = None) -> bytes:
    exif = Image.Exif()
    exif[271] = "Canon"
    exif[272] = "Canon EOS R5"
    if description:
        exif[270] = description
    if software:
        exif[305] = software
    sub = exif.get_ifd(EXIF_IFD)
    sub[0x829A] = 1 / 250
    sub[0x8827] = 200
    kw: dict = {"exif": exif.tobytes()}
    if comment:
        kw["comment"] = comment
    if xmp:
        kw["xmp"] = xmp.encode("utf-8")
    buf = io.BytesIO()
    _pixels().save(buf, format="JPEG", **kw)
    return buf.getvalue()


# 테스트용 XMP 앞·뒤 틀
# 1. 사이에 dc:subject·CreatorTool 같은 요소를 넣어 완성된 XMP 를 만듦
_XMP_HEAD = '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description>'
_XMP_TAIL = "</rdf:Description></rdf:RDF></x:xmpmeta>"


# 카메라 정보 없이 사람 칸만 넣은 JPEG 만들기
# 1. description(ImageDescription)·comment(JPEG COM)·xmp 중 필요한 것만 → Make·Model·노출 정보가 없어서 +1 조건이 안 됨
def _plain_jpeg(description: str | None = None, comment: bytes | None = None, xmp: str | None = None) -> bytes:
    kw: dict = {}
    if description:
        exif = Image.Exif()
        exif[270] = description
        kw["exif"] = exif.tobytes()
    if comment:
        kw["comment"] = comment
    if xmp:
        kw["xmp"] = xmp.encode("utf-8")
    buf = io.BytesIO()
    _pixels().save(buf, format="JPEG", **kw)
    return buf.getvalue()


# 사람 칸 문장 목록 (첫 검토 8개 + 재검토 6개, 그리고 기대하는 "언급" 도구 이름)
# 1. 약한 키워드만 있는 문장(firefly·flux·grok·ai generated)은 언급도 남기지 않음 → None
# 2. 강한 키워드가 보이는 문장(Imagen 1, Gemini 4, ideogram, Midjourney, Google Gemini)은 언급 → 도구 이름
_HUMAN_TEXTS = [
    ({"description": "A firefly at dusk"}, None),
    ({"description": "Firefly Lane, Seattle"}, None),
    ({"description": "Original photo - not AI generated"}, None),
    ({"description": "Solar flux measurement"}, None),
    ({"description": "Flux Bikes team"}, None),
    ({"description": "Grok the river (2024)"}, None),
    ({"comment": b"No AI generated content"}, None),
    ({"xmp": _XMP_HEAD + "<dc:subject><rdf:Bag><rdf:li>firefly</rdf:li><rdf:li>night</rdf:li></rdf:Bag></dc:subject>" + _XMP_TAIL}, None),
    ({"description": "Imagen 1 de 5: la playa"}, "Imagen"),
    ({"description": "Fotografia - imagen 2"}, "Imagen"),
    ({"description": "Gemini 4 astronaut Ed White spacewalk"}, "Gemini"),
    ({"description": "Chinese ideogram on temple sign"}, "Ideogram"),
    ({"comment": b"Midjourney CEO David Holz at conference"}, "Midjourney"),
    ({"xmp": _XMP_HEAD + "<dc:description>Google Gemini launch event</dc:description>" + _XMP_TAIL}, "Gemini"),
]


# 사람 칸 문장 → 카메라 사진이면 +1 그대로 확인
# 1. Canon 카메라 EXIF JPEG 의 ImageDescription·JPEG 코멘트·XMP 본문에 어떤 문장이 있어도 +1, 문구도 카메라 문구 그대로
# 2. 언급(mention)이 있는 문장이어도 +1 이면 ai_tag_found 를 남기지 않음 (언급은 0 일 때만)
@pytest.mark.parametrize("kwargs, mention", _HUMAN_TEXTS)
def test_human_text_never_blocks_camera(kwargs, mention):
    r = _run(_canon_jpeg(**kwargs), "image/jpeg")
    assert r.status_code == META_CAMERA, r.detail
    assert r.detail == "카메라 촬영 정보 확인 (Canon EOS R5)"
    assert r.ai_tag_found is None, mention


# 사람 칸 문장 → 카메라 정보가 없으면 0 + 언급 문구 확인
# 1. 강한 키워드가 보이면 0, detail "설명에 AI 도구 이름 언급 (참고, 중립)", ai_tag_found = 도구 이름
# 2. 약한 키워드만 있으면 0, 기존 중립 문구, ai_tag_found 없음
@pytest.mark.parametrize("kwargs, mention", _HUMAN_TEXTS)
def test_human_text_mention_is_neutral(kwargs, mention):
    r = _run(_plain_jpeg(**kwargs), "image/jpeg")
    assert r.status_code == META_NEUTRAL
    assert r.score_delta == 0
    if mention:
        assert (r.detail, r.ai_tag_found) == ("설명에 AI 도구 이름 언급 (참고, 중립)", mention)
    else:
        assert (r.detail, r.ai_tag_found) == (DETAIL_NEUTRAL, None)


# EXIF UserComment·ImageDescription 의 AI 도구 이름 → 0 + 언급 확인
# 1. 예전에는 -1 이었지만 사람 칸이라 이제 0 / Software 는 기계 칸이라 같은 이름이면 -1
def test_exif_human_fields_are_mention_only():
    exif = Image.Exif()
    exif.get_ifd(EXIF_IFD)[0x9286] = b"ASCII\x00\x00\x00generated with Stable Diffusion"
    buf = io.BytesIO()
    _pixels().save(buf, format="JPEG", exif=exif.tobytes())
    r = _run(buf.getvalue(), "image/jpeg")
    assert (r.status_code, r.detail, r.ai_tag_found) == (META_NEUTRAL, "설명에 AI 도구 이름 언급 (참고, 중립)", "Stable Diffusion")
    assert _run(_jpeg({270: "Midjourney v6"}), "image/jpeg").status_code == META_NEUTRAL
    assert _run(_jpeg({305: "Midjourney v6"}), "image/jpeg").status_code == META_AI_SIGNATURE


# 기계 칸의 강한 키워드·CreatorTool 약한 키워드 → 카메라 EXIF 가 있어도 -1 확인
# 1. Software="Adobe Firefly"(강한) / XMP CreatorTool="Firefly Image 3"(약한, XMP 는 카메라 정보와 상관없이 기계 칸)
@pytest.mark.parametrize(
    "kwargs, tool",
    [
        ({"software": "Adobe Firefly"}, "Adobe Firefly"),
        ({"xmp": _XMP_HEAD + "<xmp:CreatorTool>Firefly Image 3</xmp:CreatorTool>" + _XMP_TAIL}, "Firefly"),
    ],
)
def test_program_field_weak_keywords_are_ai(kwargs, tool):
    r = _run(_canon_jpeg(**kwargs), "image/jpeg")
    assert r.status_code == META_AI_SIGNATURE
    assert r.ai_tag_found == tool


# JPEG 코멘트(COM 마커) 처리 확인
# 1. 사람 칸이라 강한 키워드("Made with Midjourney")도 -1 아님 → 카메라 정보 없으면 0 + 언급
# 2. raw_tags 키는 jpeg:comment 이고 원문 대신 '(있음)' 만 저장 → png: 오표기·개인정보 저장 없음
def test_jpeg_comment_mention_and_raw_key():
    r = _run(_plain_jpeg(comment=b"Made with Midjourney"), "image/jpeg")
    assert (r.status_code, r.ai_tag_found) == (META_NEUTRAL, "Midjourney")
    r = _run(_canon_jpeg(comment=b"family trip"), "image/jpeg")
    assert r.raw_tags.get("jpeg:comment") == "(있음)"
    assert not any(k.startswith("png:") for k in r.raw_tags)


# ── 검토 반영: ReDoS·크기 상한 ──────────────────────────────
# PNG 청크 하나 만들기
# 1. 길이 + 타입 + 데이터 + CRC → Pillow·Stage 1 이 정상 청크로 읽음
def _chunk(ctype: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data))


# 청크를 IEND 바로 앞에 끼워 넣은 PNG 만들기
# 1. chunks 는 완성된 청크 바이트들 → 이미지 데이터(IDAT) 뒤 위치 / base 를 주면 그 PNG 에, 없으면 빈 PNG 에 넣음
def _png_with_chunks(*chunks: bytes, base: bytes | None = None) -> bytes:
    raw = base or _png()
    iend = raw.rindex(b"IEND") - 4
    return raw[:iend] + b"".join(chunks) + raw[iend:]


# iTXt 청크 만들기
# 1. compress=True 면 zlib 압축 → 수백 바이트 파일 안에 큰 텍스트를 숨긴 공격 흉내
def _itxt(key: str, text: str, compress: bool) -> bytes:
    body = zlib.compress(text.encode("utf-8")) if compress else text.encode("utf-8")
    flags = b"\x01\x00" if compress else b"\x00\x00"
    return _chunk(b"iTXt", key.encode("latin-1") + b"\x00" + flags + b"\x00\x00" + body)


# ReDoS 공격 흉내 XMP (256KB)
# 1. "매치는 적게 + 닫는 "<" 없이 긴 채움" → 지금 코드 약 0.01초, 예전 제곱 시간 정규식은 5~7초(측정)라 회귀하면 확실히 걸림
_REDOS_DST = ((":DigitalSourceType>" + "a" * 110) * 2000)[:256 * 1024]
_REDOS_CT = ((":CreatorTool>" + "a" * 52) * 4000)[:256 * 1024]


# XMP 정규식 ReDoS 입력이 빨리 끝나는지 확인 (기준 1초)
# 1. 정규식 단독으로 _REDOS_DST·_REDOS_CT → 1초 안, 값 없음
# 2. 같은 입력을 압축 iTXt XMP 로 넣은 수 KB PNG 도 analyze_metadata 가 1초 안에 끝나고 예외 없이 0
def test_xmp_redos_is_fast():
    t = time.perf_counter()
    assert s1._xmp_ai_source(_REDOS_DST) == (None, None)
    assert s1._xmp_creator_tool(_REDOS_CT) is None
    assert time.perf_counter() - t < 1.0

    raw = _png_with_chunks(_itxt("XML:com.adobe.xmp", _REDOS_DST, compress=True))
    assert len(raw) < 10000
    t = time.perf_counter()
    r = _run(raw, "image/png")
    assert time.perf_counter() - t < 1.0
    assert r.status_code == META_NEUTRAL


# CreatorTool 공백 반복 최악 입력 확인 (재검토 2번)
# 1. ":CreatorTool>" 뒤 공백 25만 개, (":CreatorTool>" + 공백 600) * 400 → 값이 공백으로 시작할 수 없어서 되돌아가기가 짧음
# 2. 같은 공격을 압축 iTXt XMP 로 넣은 수백 바이트 PNG 도 빨리 끝남
def test_creator_tool_whitespace_worst_case():
    for xmp in (":CreatorTool>" + " " * 250_000, (":CreatorTool>" + " " * 600) * 400):
        t = time.perf_counter()
        assert s1._xmp_creator_tool(xmp[: s1.MAX_XMP_CHARS]) is None
        assert time.perf_counter() - t < 3.0
    raw = _png_with_chunks(_itxt("XML:com.adobe.xmp", ":CreatorTool>" + " " * 250_000, compress=True))
    t = time.perf_counter()
    assert _run(raw, "image/png").status_code == META_NEUTRAL
    assert time.perf_counter() - t < 3.0
    # 정상 값은 그대로 읽힘 (앞뒤 공백 허용)
    assert s1._xmp_creator_tool("<xmp:CreatorTool>  Adobe Photoshop 25.0 </xmp:CreatorTool>") == "Adobe Photoshop 25.0"


# 64KB 자르기가 실제로 걸리는지 확인
# 1. PNG parameters(기계 칸) 앞에 70KB 를 채우고 그 뒤에만 "midjourney" → 64KB 에서 잘려서 못 찾음 → 0
# 2. 같은 키워드를 64KB 안쪽에 두면 찾음 → -1 (자르기 때문에 못 찾은 것임을 대조로 확인)
def test_text_is_cut_at_64kb():
    filler = "x " * 35_000
    late = _png_with_chunks(_itxt("parameters", filler + "made with midjourney", compress=True))
    early = _png_with_chunks(_itxt("parameters", "made with midjourney " + filler, compress=True))
    assert len(filler) > s1.MAX_TEXT_CHARS
    assert _run(late, "image/png").status_code == META_NEUTRAL
    assert _run(early, "image/png").ai_tag_found == "Midjourney"


# PNG XMP 가 한 번만 들어가는지 확인
# 1. Pillow 는 같은 XMP 를 info["xmp"]·info["XML:com.adobe.xmp"] 두 곳에 넣지만 Stage 1 은 청크에서 한 번만 읽음 → 검사 길이가 2배가 되지 않음
def test_png_xmp_not_duplicated():
    xmp = "<x:xmpmeta><a:DigitalSourceType>digitalCapture</a:DigitalSourceType></x:xmpmeta>"
    meta = s1._collect_texts(_png({"XML:com.adobe.xmp": xmp}))
    assert not meta.error
    assert meta.xmp == xmp


# ── 검토 반영: PNG 청크 직접 읽기 (APNG·압축폭탄) ─────────────
# 30프레임 APNG 가 픽셀 디코딩 없이 빨리 끝나는지 확인
# 1. PngImageFile.load 를 부르면 실패하게 바꿔 둠 → Stage 1 이 프레임을 디코딩하지 않는다는 증거 (디코딩하면 파싱 오류 문구가 나옴)
# 2. 마지막 프레임 뒤에 넣은 tEXt(parameters) 는 여전히 읽혀서 -1
def test_apng_frames_not_decoded(monkeypatch):
    from PIL import PngImagePlugin

    frames = [Image.new("RGB", (400, 400), (i * 8, 0, 0)) for i in range(30)]
    buf = io.BytesIO()
    frames[0].save(buf, format="PNG", save_all=True, append_images=frames[1:])
    raw = buf.getvalue()
    assert raw.count(b"fdAT") >= 29
    iend = raw.rindex(b"IEND") - 4
    late = raw[:iend] + _chunk(b"tEXt", b"parameters\x00Steps: 20, Sampler: Euler") + raw[iend:]

    # PngImageFile.load 대신 쓸 함수
    # 1. 불리면 바로 실패 → Stage 1 이 픽셀을 디코딩하면 파싱 오류 문구가 나와 assert 가 잡음
    def no_load(self):
        raise AssertionError("픽셀 디코딩 금지")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", no_load)
    t = time.perf_counter()
    r = analyze_metadata(raw, None, "image/png")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_NEUTRAL)
    r = analyze_metadata(late, None, "image/png")
    assert (r.status_code, r.ai_tag_found) == (META_AI_SIGNATURE, "Stable Diffusion")
    assert time.perf_counter() - t < 1.0


# zTXt 압축폭탄 확인
# 1. 20MB 로 풀리는 zTXt(parameters, 앞에 midjourney) → 1MB 상한을 넘어서 그 청크만 버림 → 예외 없이 0·"메타데이터를 읽지 못함", 빨리 끝남
# 2. 같은 내용의 작은 zTXt 는 정상으로 읽혀서 -1 (청크 해석 자체는 동작, 버려서 못 찾은 것임을 대조로 확인)
def test_ztxt_bomb_is_dropped():
    bomb = _chunk(b"zTXt", b"parameters\x00\x00" + zlib.compress(b"midjourney " + b"a" * 20_000_000, 9))
    t = time.perf_counter()
    r = _run(_png_with_chunks(bomb), "image/png")
    assert time.perf_counter() - t < 3.0
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_PARSE_ERROR)

    small = _chunk(b"zTXt", b"parameters\x00\x00" + zlib.compress(b"made with midjourney"))
    assert _run(_png_with_chunks(small), "image/png").status_code == META_AI_SIGNATURE


# PNG 텍스트 청크 개수 상한 확인 (재검토 4번)
# 1. 의미 없는 tEXt 1000개 뒤에 AI 표시 → 64개까지만 읽음 → 0 이지만 "메타데이터를 읽지 못함" 으로 표시 (상한 뒤 정보를 "없음" 으로 넘기지 않음)
def test_png_text_chunk_count_limit():
    chunks = [_chunk(b"tEXt", f"k{i}\x00v".encode()) for i in range(1000)]
    chunks.append(_chunk(b"tEXt", b"Software\x00Midjourney"))
    t = time.perf_counter()
    r = _run(_png_with_chunks(*chunks), "image/png")
    assert time.perf_counter() - t < 3.0
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_PARSE_ERROR)


# PNG 청크 순회 상한 확인 (재검토 4번)
# 1. 길이 0 청크 20만 개 넘게 → IEND 를 못 만나고 멈춤 → 오류 표시(True), 빨리 끝남
def test_png_chunk_walk_limit():
    zero = _chunk(b"zzZz", b"")
    raw = _png_with_chunks(*([zero] * (s1.MAX_PNG_CHUNKS + 10)))
    t = time.perf_counter()
    assert s1._read_png_chunks(raw).error is True
    assert time.perf_counter() - t < 3.0


# 카메라 EXIF(eXIf 청크)가 든 PNG·WEBP 만들기
# 1. extra_chunks 개수만큼 빈 청크를 뒤에 붙임 → 청크가 아주 많은 파일 흉내
def _camera_container(fmt: str, extra_chunks: int) -> tuple[bytes, str]:
    exif = Image.Exif()
    exif[271] = "Canon"
    exif[272] = "Canon EOS R5"
    exif.get_ifd(EXIF_IFD)[0x829A] = 1 / 250
    buf = io.BytesIO()
    _pixels().save(buf, format=fmt, exif=exif.tobytes())
    raw = buf.getvalue()
    if fmt == "PNG":
        return _png_with_chunks(*([_chunk(b"zzZz", b"")] * extra_chunks), base=raw), "image/png"
    body = raw[12:] + b"XXXX\x00\x00\x00\x00" * extra_chunks
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WEBP" + body, "image/webp"


# 청크가 1만 개를 넘는 PNG·WEBP 는 C2PA Reader 를 부르지 않는지 확인 (재검토 3번)
# 1. c2pa 를 "불리면 실패" 하는 가짜로 바꿈 → 청크 과다 파일에서는 불리지 않아야 함
# 2. 결과는 0 + "C2PA 읽기 실패", 카메라 EXIF 가 있어도 +1 차단 / 청크가 적으면 Reader 를 부르고 +1 그대로
@pytest.mark.parametrize("fmt", ["PNG", "WEBP"])
def test_too_many_chunks_skips_c2pa(monkeypatch, fmt):
    calls = []
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: calls.append(mime) or ("none", None))

    many, mime = _camera_container(fmt, s1.MAX_C2PA_CONTAINER_CHUNKS + 5)
    t = time.perf_counter()
    r = analyze_metadata(many, Image.open(io.BytesIO(many)).info.get("exif"), mime)
    assert time.perf_counter() - t < 3.0
    assert (r.status_code, r.detail) == (META_NEUTRAL, "C2PA 읽기 실패 (중립 처리)")
    assert calls == []

    few, mime = _camera_container(fmt, 10)
    r = analyze_metadata(few, Image.open(io.BytesIO(few)).info.get("exif"), mime)
    assert r.status_code == META_CAMERA
    assert calls == [mime]


# ── 검토 반영: C2PA 체인·라벨·읽기 실패 ──────────────────────
# BFS 최소 깊이 확인 (검토 5번 시나리오)
# 1. active 의 ingredient 가 [L0, X], L0→…→L14→X 긴 경로, X 의 부모가 AI → 짧은 경로(깊이 2)로 찾아서 -1
def test_chain_bfs_shortest_path():
    manifests = {"urn:ai": _m([("c2pa.created", "trainedAlgorithmicMedia")])}
    manifests["urn:x"] = _m([("c2pa.edited", "composite")], "urn:ai")
    for i in range(15):
        manifests[f"urn:l{i}"] = _m([("c2pa.edited", "composite")], f"urn:l{i + 1}" if i < 14 else "urn:x")
    active = _m([("c2pa.edited", "composite")])
    active["ingredients"] = [
        {"relationship": "parentOf", "active_manifest": "urn:l0"},
        {"relationship": "componentOf", "active_manifest": "urn:x"},
    ]
    manifests["urn:active"] = active
    assert _judge_c2pa({"active_manifest": "urn:active", "manifests": manifests})[0] == META_AI_SIGNATURE


# 깊이 경계(16/17) 확인
# 1. active(깊이 0) 에서 parentOf 로 이어진 선형 체인 → AI 표시가 깊이 16 이면 -1, 깊이 17 이면 찾지 않음
@pytest.mark.parametrize("ai_depth, expected", [(16, META_AI_SIGNATURE), (17, META_NEUTRAL)])
def test_chain_depth_boundary(ai_depth, expected):
    manifests = {}
    for i in range(ai_depth):
        manifests[f"urn:{i}"] = _m([("c2pa.edited", "composite")], f"urn:{i + 1}")
    manifests[f"urn:{ai_depth}"] = _m([("c2pa.created", "trainedAlgorithmicMedia")])
    assert _judge_c2pa({"active_manifest": "urn:0", "manifests": manifests})[0] == expected


# assertion 라벨 "__N" 접미사 확인 (검토 6번)
# 1. "c2pa.actions.v2__1" 에 trainedAlgorithmicMedia → 접미사를 떼고 비교해서 -1
def test_action_label_suffix():
    m = _m([("c2pa.created", "trainedAlgorithmicMedia")])
    m["assertions"][0]["label"] = "c2pa.actions.v2__1"
    assert _judge_c2pa(m)[0] == META_AI_SIGNATURE


# C2PA AI 합성·편집 문구 확인
# 1. compositeWithTrainedAlgorithmicMedia 만 있으면 "AI 합성·편집 이미지로 표시됨 (Adobe)", 점수는 그대로 -1
def test_c2pa_composite_only_detail():
    store = {"active_manifest": "urn:a", "manifests": {"urn:a": _m([("c2pa.edited", "compositeWithTrainedAlgorithmicMedia")], gen=[{"name": "Adobe Photoshop"}])}}
    assert _judge_c2pa(store) == (META_AI_SIGNATURE, "C2PA 서명: AI 합성·편집 이미지로 표시됨 (Adobe)")


# 가짜 c2pa 모듈 만들기 (Reader.try_create 동작을 정해 둠)
# 1. behavior: None 반환(매니페스트 없음), 예외 클래스("boom" 으로 만들어 냄), 예외 객체(그대로 냄) 중 하나
def _fake_c2pa(behavior):
    import types

    # 가짜 c2pa.Context (close 만 있음)
    # 1. _read_c2pa 가 finally 에서 close 를 부르므로 필요
    class _Ctx:
        # 자원 정리 흉내
        # 1. 아무것도 하지 않음 → 실제 Context.close 처럼 예외 없이 끝남
        def close(self):
            pass

    # 가짜 c2pa.Reader
    # 1. try_create 가 behavior 대로 None 을 돌려주거나 예외를 냄
    class _Reader:
        # Reader.try_create 흉내
        # 1. behavior 가 예외 객체·예외 클래스면 그 예외를 내고, 아니면 behavior 를 그대로 돌려줌
        @staticmethod
        def try_create(*args):
            if isinstance(behavior, Exception):
                raise behavior
            if isinstance(behavior, type) and issubclass(behavior, Exception):
                raise behavior("boom")
            return behavior

    mod = types.ModuleType("c2pa")
    mod.Context = type("Context", (), {"from_dict": staticmethod(lambda cfg: _Ctx())})
    mod.Reader = _Reader
    return mod


# 가짜 c2pa 오류 클래스 (실제 0.39 의 _C2paSignature·_C2paNotSupported 와 같은 이름)
# 1. Stage 1 은 이름이 NotSupported 로 끝나는지로 "형식 미지원" 을 구분함
class _C2paSignature(Exception):
    pass


# 가짜 "형식 미지원" 오류
# 1. 이 오류는 C2PA 흔적이 있어도 none 으로 처리돼야 함
class _C2paNotSupported(Exception):
    pass


# C2PA 읽기 결과 3가지 구분 확인 (검토 7번)
# 1. 파일에 C2PA 흔적(jumb·c2pa)이 있는데 Reader 오류 → error → 카메라 EXIF 가 있어도 0, "C2PA 읽기 실패"
# 2. 같은 오류라도 C2PA 흔적이 없으면 none → EXIF +1 허용 / NotSupported·매니페스트 없음(None) 도 none
def test_c2pa_read_failure_blocks_camera(monkeypatch):
    camera = _canon_jpeg()
    with_marker = camera + b"jumb....c2pa"  # 파일 끝에 붙인 C2PA 흔적 (JPEG 디코딩에는 영향 없음)

    monkeypatch.setitem(sys.modules, "c2pa", _fake_c2pa(_C2paSignature))
    assert s1._read_c2pa(with_marker, "image/jpeg") == ("error", None)
    r = _run(with_marker, "image/jpeg")
    assert (r.status_code, r.detail, r.has_c2pa) == (META_NEUTRAL, "C2PA 읽기 실패 (중립 처리)", True)
    assert _run(camera, "image/jpeg").status_code == META_CAMERA

    monkeypatch.setitem(sys.modules, "c2pa", _fake_c2pa(_C2paNotSupported))
    assert s1._read_c2pa(with_marker, "image/jpeg") == ("none", None)
    monkeypatch.setitem(sys.modules, "c2pa", _fake_c2pa(None))
    assert s1._read_c2pa(with_marker, "image/jpeg") == ("none", None)
    assert _run(with_marker, "image/jpeg").status_code == META_CAMERA


# C2PA 판정 중 예외·이상한 형식 확인 (검토 7번)
# 1. _judge_c2pa 안에서 예외 → "C2PA 읽기 실패" → 카메라 EXIF +1 을 막음, raw_tags["c2pa"] 도 "읽기 실패"
# 2. Invalid + assertions 가 숫자(5)인 이상한 매니페스트 → 서명 실패로 0 (예전엔 EXIF +1 이 새어 나갔음)
def test_c2pa_judge_error_blocks_camera(monkeypatch):
    # _digital_source_types 대신 쓸 함수
    # 1. 불리면 예외 → _judge_c2pa_store 의 예외 처리 경로를 탐
    def boom(_m):
        raise RuntimeError("bad")

    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", _store("digitalCapture")))
    monkeypatch.setattr(s1, "_digital_source_types", boom)
    r = _run(_canon_jpeg(), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, "C2PA 읽기 실패 (중립 처리)")
    assert r.raw_tags["c2pa"] == "읽기 실패"
    monkeypatch.undo()

    weird = {"active_manifest": "urn:a", "manifests": {"urn:a": {"assertions": 5}},
             "validation_state": "Invalid", "validation_status": [{"code": "claimSignature.mismatch"}]}
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", weird))
    r = _run(_canon_jpeg(), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, "C2PA 서명 검증 실패 (중립 처리)")


# ── 원격 매니페스트 · detail 우선순위 ──────────────────────────
# 가짜 "원격 매니페스트" 오류 (0.39 실제 동작 흉내)
# 1. 0.39 는 RemoteManifest 하위 클래스가 아니라 기본 C2paError 를 "Remote: must fetch ..." 메시지와 함께 냄 → 클래스 이름도 C2paError 로 맞춤
class C2paError(Exception):
    pass


# 가짜 RemoteManifest 오류 클래스 (클래스 이름으로 구분되는 경우)
# 1. 메시지에 remote 가 없어도 클래스 이름만으로 원격으로 판단돼야 함
class _C2paRemoteManifest(Exception):
    pass


# 원격 매니페스트 파일 → 0 + "C2PA 원격 정보" 확인
# 1. Reader 가 "Remote: must fetch remote manifests from url …" 오류(메시지 방식) 또는 RemoteManifest 클래스 오류 → remote
# 2. 카메라 EXIF 가 있어도 +1 을 주지 않고 0, has_c2pa=True / 파일 안에 JUMBF 가 없어도 마찬가지
@pytest.mark.parametrize("error", [
    C2paError("Remote: must fetch remote manifests from url https://example.invalid/m.c2pa"),
    _C2paRemoteManifest("boom"),
])
def test_remote_manifest_blocks_camera(monkeypatch, error):
    camera = _canon_jpeg()
    assert not s1._has_c2pa_marker(camera)
    monkeypatch.setitem(sys.modules, "c2pa", _fake_c2pa(error))
    assert s1._read_c2pa(camera, "image/jpeg") == ("remote", None)
    r = _run(camera, "image/jpeg")
    assert (r.status_code, r.detail, r.has_c2pa) == (META_NEUTRAL, "C2PA 원격 정보 (오프라인이라 확인 안 함, 중립)", True)
    assert r.raw_tags["c2pa"] == "원격 (확인 안 함)"


# 실제 c2pa 0.39 로 원격 매니페스트만 가리키는 JPEG 확인
# 1. XMP dcterms:provenance 에 URL 만 있는 파일을 Stage 1 과 같은 설정으로 직접 읽음
#    → 오류 메시지가 "Remote: must fetch …"(= 받으러 가지 않고 멈춤)인지 확인. 받으러 갔다 실패하면 다른 문구가 나와 이 테스트가 실패함
# 2. Stage 1 은 이 파일을 remote 로 분류하고 0 + "C2PA 원격 정보"
# 3. 소켓은 Rust 쪽이라 파이썬에서 막아 볼 수 없음 → 메시지로만 확인 (DNS 질의 여부까지는 증명하지 못함)
def test_real_c2pa_remote_manifest_reference():
    c2pa = pytest.importorskip("c2pa")
    xmp = (_XMP_HEAD.replace("<rdf:Description>", "")
           + '<rdf:Description xmlns:dcterms="http://purl.org/dc/terms/" dcterms:provenance="https://example.invalid/m.c2pa"/>'
           + "</rdf:RDF></x:xmpmeta>")
    raw = _canon_jpeg(xmp=xmp)
    ctx = c2pa.Context.from_dict(s1._C2PA_OFFLINE_SETTINGS)
    with pytest.raises(Exception) as info:
        c2pa.Reader.try_create("image/jpeg", io.BytesIO(raw), None, ctx)
    assert str(info.value).startswith("Remote: must fetch remote manifests")
    assert s1._read_c2pa(raw, "image/jpeg") == ("remote", None)
    r = _run(raw, "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, "C2PA 원격 정보 (오프라인이라 확인 안 함, 중립)")


# 중립 detail 우선순위 확인 (편집 흔적 > 언급)
# 1. 카메라 정보 없이 Software=Photoshop + ImageDescription 에 Midjourney 언급 → "편집 프로그램 사용 흔적"
# 2. 편집 흔적이 없으면 언급 문구
def test_editing_detail_wins_over_mention():
    r = _run(_jpeg({305: "Adobe Photoshop 25.0", 270: "inspired by Midjourney art"}), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_EDITING)
    r = _run(_jpeg({270: "inspired by Midjourney art"}), "image/jpeg")
    assert r.detail == "설명에 AI 도구 이름 언급 (참고, 중립)"


# ── 마지막 점검 반영: B-1·B-2·A-2·C-1·경계값·빠진 경로 ──────────
# XMP 본문 글자는 태그·속성 자리가 아니면 무시 확인 (B-1 회귀)
# 1. dc:description 본문의 'DigitalSourceType="trainedAlgorithmicMedia"', 'CreatorTool="Firefly"' 글자 → -1 아님, 카메라 +1 그대로
# 2. 같은 값을 진짜 속성 자리(Iptc4xmpExt:DigitalSourceType=)에 두면 -1
@pytest.mark.parametrize("body", [
    'see IPTC DigitalSourceType="trainedAlgorithmicMedia" spec',
    'tool CreatorTool="Firefly" note',
])
def test_xmp_body_text_is_not_machine_field(body):
    xmp = _XMP_HEAD + f"<dc:description>{body}</dc:description>" + _XMP_TAIL
    r = _run(_canon_jpeg(xmp=xmp), "image/jpeg")
    assert r.status_code == META_CAMERA, r.detail
    real = _XMP_HEAD.replace("<rdf:Description>", f'<rdf:Description Iptc4xmpExt:DigitalSourceType="{_IPTC}trainedAlgorithmicMedia">') + _XMP_TAIL
    assert _run(_canon_jpeg(xmp=real), "image/jpeg").status_code == META_AI_SIGNATURE


# Software 약한 키워드와 카메라 정보 충돌 확인 (B-2)
# 1. Canon EXIF + Software "FireFly 8SE V1.0"(실제 액션캠) → -1 도 +1 도 아닌 0, "프로그램 이름에 AI 도구와 같은 단어"
# 2. Make·Model 없음 + Software "Flux" → -1 / Canon EXIF + Software "Adobe Firefly"(강한 키워드) → -1
def test_weak_software_keyword_with_camera_is_neutral():
    r = _run(_canon_jpeg(software="FireFly 8SE V1.0"), "image/jpeg")
    assert (r.status_code, r.detail, r.ai_tag_found) == (META_NEUTRAL, DETAIL_WEAK_CONFLICT, None)
    r = _run(_jpeg({305: "Flux"}), "image/jpeg")
    assert (r.status_code, r.ai_tag_found) == (META_AI_SIGNATURE, "FLUX")
    r = _run(_canon_jpeg(software="Adobe Firefly"), "image/jpeg")
    assert (r.status_code, r.ai_tag_found) == (META_AI_SIGNATURE, "Adobe Firefly")


# Software 약한 키워드 충돌은 C2PA 카메라 서명 +1 도 막는지 확인 (B-2)
# 1. C2PA digitalCapture(+1 근거) + Canon EXIF + Software "Grok" → 신호 충돌이라 0 + "같은 단어" 문구
def test_weak_conflict_blocks_c2pa_camera(monkeypatch):
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", _store("digitalCapture")))
    r = _run(_canon_jpeg(software="Grok"), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_WEAK_CONFLICT)


# 64KB 를 넘는 ComfyUI prompt JSON 확인 (A-2)
# 1. 노드가 많아 111KB 인 prompt JSON → 64KB 에서 잘려 JSON 으로는 못 읽지만, 자르기 전 원문의 "class_type" 으로 -1
def test_large_comfyui_prompt_is_detected():
    prompt = {str(i): {"class_type": "KSampler", "inputs": {"seed": i, "text": "x" * 60}} for i in range(1200)}
    text = json.dumps(prompt)
    assert len(text) > s1.MAX_TEXT_CHARS
    r = _run(_png_with_chunks(_itxt("prompt", text, compress=True)), "image/png")
    assert (r.status_code, r.ai_tag_found) == (META_AI_SIGNATURE, "ComfyUI")


# 원격 판별 메시지가 너무 넓지 않은지 확인 (C-1)
# 1. "could not fetch the remote manifest" 처럼 실제로 받으러 갔다 실패한 문구는 원격이 아님 → C2PA 흔적이 없으면 none
# 2. "Remote: must fetch remote manifests …" 는 원격
def test_remote_message_is_narrow():
    assert s1._is_remote_manifest_error(Exception("could not fetch the remote manifest: timeout"), None) is False
    assert s1._is_remote_manifest_error(Exception("remote manifest exceeds the size limit"), None) is False
    assert s1._is_remote_manifest_error(Exception("Remote: must fetch remote manifests from url https://x"), None) is True


# PNG 사람 키(Description·Comment)의 강한 키워드 → 0 + 언급 확인
# 1. PNG 는 기계 키(parameters·prompt·workflow·software) 밖이면 사람 칸 → -1 아님
@pytest.mark.parametrize("key", ["Description", "Comment", "Title"])
def test_png_human_keys_are_mention_only(key):
    r = _run(_png({key: "made with Midjourney"}), "image/png")
    assert (r.status_code, r.detail, r.ai_tag_found) == (META_NEUTRAL, DETAIL_MENTION, "Midjourney")


# WEBP 의 XMP·EXIF 경로 확인
# 1. WEBP XMP 의 IPTC trainedAlgorithmicMedia → -1 / WEBP EXIF 의 카메라 정보 → +1 / WEBP EXIF Software=Midjourney → -1
def test_webp_xmp_and_exif_paths():
    exif = Image.Exif()
    exif[271] = "Canon"
    exif[272] = "Canon EOS R5"
    exif.get_ifd(EXIF_IFD)[0x829A] = 1 / 250
    buf = io.BytesIO()
    _pixels().save(buf, format="WEBP", exif=exif.tobytes())
    assert _run(buf.getvalue(), "image/webp").status_code == META_CAMERA

    exif[305] = "Midjourney v6"
    buf = io.BytesIO()
    _pixels().save(buf, format="WEBP", exif=exif.tobytes())
    assert _run(buf.getvalue(), "image/webp").ai_tag_found == "Midjourney"

    xmp = _XMP_HEAD.replace("<rdf:Description>", f'<rdf:Description Iptc4xmpExt:DigitalSourceType="{_IPTC}trainedAlgorithmicMedia">') + _XMP_TAIL
    buf = io.BytesIO()
    _pixels().save(buf, format="WEBP", xmp=xmp.encode("utf-8"))
    r = _run(buf.getvalue(), "image/webp")
    assert (r.status_code, r.detail) == (META_AI_SIGNATURE, "IPTC 표시: AI 생성 이미지")


# 중립 detail 우선순위 나머지 확인
# 1. 파싱 오류 > 편집 흔적: IEND 없는(잘린) PNG 의 eXIf Software=Photoshop → "메타데이터를 읽지 못함"
# 2. 언급 > "C2PA 정보 있음": C2PA(AI·카메라 표시 없음) + 사람 칸 Midjourney → 언급 문구
def test_neutral_detail_priority_rest(monkeypatch):
    exif = Image.Exif()
    exif[305] = "Adobe Photoshop 25.0"
    png = _png_with_chunks(_chunk(b"eXIf", exif.tobytes()[6:] if exif.tobytes().startswith(b"Exif") else exif.tobytes()))
    cut = png[: png.rindex(b"IEND") - 4]  # IEND 를 잘라 냄 → 끝까지 못 읽음
    r = analyze_metadata(cut, None, "image/png")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_PARSE_ERROR)

    plain = {"active_manifest": "urn:a", "manifests": {"urn:a": _m([("c2pa.edited", "composite")])}}
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", plain))
    r = _run(_plain_jpeg(description="inspired by Midjourney"), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_MENTION)


# PNG 텍스트 청크 개수 경계 확인 (64 / 65)
# 1. 텍스트 청크 64개 → 다 읽음(오류 아님) / 65개 → 마지막 하나를 못 읽어 오류 표시
@pytest.mark.parametrize("count, error", [(64, False), (65, True)])
def test_png_text_chunk_boundary(count, error):
    chunks = [_chunk(b"tEXt", f"k{i}\x00v".encode()) for i in range(count)]
    assert s1._read_png_chunks(_png_with_chunks(*chunks)).error is error


# C2PA 건너뛰기 청크 수 경계 확인 (10000 / 10001)
# 1. PNG 청크(IHDR·IDAT·IEND 포함) 총 10000개 → Reader 를 부름 / 10001개 → 건너뜀
@pytest.mark.parametrize("total, skipped", [(10_000, False), (10_001, True)])
def test_c2pa_chunk_count_boundary(total, skipped):
    base = _png()
    existing = sum(1 for c, _, _ in s1._png_chunks(base, 100) if c)
    raw = _png_with_chunks(*([_chunk(b"zzZz", b"")] * (total - existing)))
    assert sum(1 for c, _, _ in s1._png_chunks(raw, 20_000) if c) == total
    assert s1._too_many_chunks(raw) is skipped


# 압축 해제 상한 경계 확인 (정확히 1MB / 1MB+1)
# 1. 정확히 1MB 로 풀리는 zTXt → 읽힘 / 1MB+1 → 버리고 오류 표시
@pytest.mark.parametrize("size, error", [(s1.MAX_PNG_INFLATE, False), (s1.MAX_PNG_INFLATE + 1, True)])
def test_inflate_boundary(size, error):
    chunk = _chunk(b"zTXt", b"Comment\x00\x00" + zlib.compress(b"a" * size))
    out = s1._read_png_chunks(_png_with_chunks(chunk))
    assert out.error is error
    assert ("comment" in out.texts) is (not error)


# ── 삼성 SEF 편집 흔적 ──────────────────────────────────

_SEF_EDIT = b"PhotoEditor_Re_Edit_Data"
_SEF_HASH = b"Original_Path_Hash_Key"
_SEF_UTC = b"Image_UTC_Data"


# 합성 삼성 SEF 꼬리 만들기 (JPEG 뒤에 붙임)
# 1. 항목 블록들(앞 4바이트 + 이름 길이(LE) + 이름 + 데이터) → gap 만큼 0 바이트 → SEFH 표 → 크기(LE) + "SEFT"
# 2. 진짜 SEF 처럼 크기 = 12 + 12×항목 수, offset = 표 시작 - 블록 위치 (꼬리 안 상대 위치라 앞에 무엇을 붙여도 같음)
# 3. extra_count = 표에 적는 항목 수를 실제보다 늘림 / pad = 표 뒤 0 바이트(크기에 포함) → 크기 범위 검사용
def _sef_tail(entries: list[tuple[int, bytes]], gap: int = 0, extra_count: int = 0, pad: int = 0) -> bytes:
    blocks = b""
    positions = []
    for kind, name in entries:
        positions.append(len(blocks))
        blocks += struct.pack("<HH", 0, kind & 0xFFFF) + struct.pack("<I", len(name)) + name + b"\x00" * 16
    table_start = len(blocks) + gap
    table = b"SEFH" + struct.pack("<II", 107, len(entries) + extra_count)
    for (kind, _name), pos in zip(entries, positions):
        table += struct.pack("<III", kind, table_start - pos, 16)
    table += b"\x00" * pad
    return blocks + b"\x00" * gap + table + struct.pack("<I", len(table)) + b"SEFT"


# SEF 꼬리를 붙인 JPEG (기본: EXIF 없는 JPEG)
def _sef_jpeg(entries: list[tuple[int, bytes]], base: bytes | None = None, **kw) -> bytes:
    return (base if base is not None else _jpeg()) + _sef_tail(entries, **kw)


# SEF 파서: 편집 항목 유무와 같은 종류 번호(0xba1)
# 1. 이름으로만 비교 → Original_Path_Hash_Key 만 있으면 False, 두 이름이 같이 있으면 True
@pytest.mark.parametrize("entries, expected", [
    ([(0x1, _SEF_UTC), (0xBA1, _SEF_EDIT)], True),
    ([(0x1, _SEF_UTC)], False),
    ([(0xBA1, _SEF_HASH)], False),
    ([(0xBA1, _SEF_HASH), (0xBA1, _SEF_EDIT)], True),
    ([(0xBA1, _SEF_EDIT + b"X")], False),
])
def test_samsung_sef_entry_names(entries, expected):
    assert s1._has_samsung_edit(_sef_jpeg(entries)) is expected


# SEF 파서: 깨진·잘린 입력은 모두 False, 예외 없음
# 1. 깨진 SEFH / 끝을 자른 파일 / SEF 중간을 잘라 낸 파일 / 크기 값이 파일보다 큼 / 빈·짧은 입력 / bytes 가 아닌 값
def test_samsung_sef_broken_inputs():
    good = _sef_jpeg([(0xBA1, _SEF_EDIT)])
    assert s1._has_samsung_edit(good) is True

    i = good.rindex(b"SEFH")
    assert s1._has_samsung_edit(good[:i] + b"SEFX" + good[i + 4:]) is False
    assert s1._has_samsung_edit(good[:-3]) is False
    base = len(_jpeg())
    assert s1._has_samsung_edit(good[:base + 5] + good[base + 20:]) is False
    huge = bytearray(good)
    struct.pack_into("<I", huge, len(huge) - 8, len(huge) + 100)
    assert s1._has_samsung_edit(bytes(huge)) is False
    for raw in (b"", b"\xff\xd8", b"\xff\xd8SEFT", b"SEFT" * 4):
        assert s1._has_samsung_edit(raw) is False
    assert s1._has_samsung_edit(None) is False  # type: ignore[arg-type]


# SEF 파서: 크기 값 범위 (12 + 12×항목 수 ≤ 크기 ≤ 12 + 12×64)
# 1. 크기가 항목 표보다 작음(항목 수를 실제보다 크게 적음) → False
# 2. 표 뒤 여유가 있어도 상한 안이면 True / 상한을 넘으면 False
# 3. 항목 수 64 초과(65개) → False
def test_samsung_sef_size_range():
    edit = [(0xBA1, _SEF_EDIT)]
    assert s1._has_samsung_edit(_sef_jpeg(edit, extra_count=1)) is False
    assert s1._has_samsung_edit(_sef_jpeg(edit, pad=12)) is True
    assert s1._has_samsung_edit(_sef_jpeg(edit, pad=12 * 64)) is False
    assert s1._has_samsung_edit(_sef_jpeg([(0x1, _SEF_UTC)] * 63 + edit)) is True
    assert s1._has_samsung_edit(_sef_jpeg([(0x1, _SEF_UTC)] * 64 + edit)) is False
    assert s1._has_samsung_edit(_sef_jpeg(edit, extra_count=100_000)) is False


# SEF 파서: 항목 하나가 이상하면 그 항목만 건너뜀
# 1. 이름 길이 > 256 → False / offset 이 파일 앞을 넘음(블록 < 0) → False
# 2. 이상한 항목 뒤에 정상 편집 항목이 있으면 True
def test_samsung_sef_bad_entry_is_skipped():
    base = _jpeg()
    raw = bytearray(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=base))
    struct.pack_into("<I", raw, len(base) + 4, 300)
    assert s1._has_samsung_edit(bytes(raw)) is False

    raw = bytearray(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=base))
    struct.pack_into("<I", raw, raw.rindex(b"SEFH") + 12 + 4, len(raw) + 100)
    assert s1._has_samsung_edit(bytes(raw)) is False

    raw = bytearray(_sef_jpeg([(0x1, _SEF_UTC), (0xBA1, _SEF_EDIT)], base=base))
    struct.pack_into("<I", raw, raw.rindex(b"SEFH") + 12 + 4, len(raw) + 100)
    assert s1._has_samsung_edit(bytes(raw)) is True


# SEF 파서: 항목 블록이 표보다 수 MB 앞에 있어도 읽음 (공개 S8·Note8 처럼)
# 1. offset 에 상한이 생기면 이 테스트가 실패함
# 2. 20MB 파일에서도 끝부분 조각만 읽어 빨리 끝남 (느슨한 상한 0.5초)
def test_samsung_sef_far_block_and_speed():
    assert s1._has_samsung_edit(_sef_jpeg([(0xBA1, _SEF_EDIT)], gap=5 * 1024 * 1024)) is True
    raw = _sef_jpeg([(0x1, _SEF_UTC), (0xBA1, _SEF_EDIT)], gap=20 * 1024 * 1024)
    t = time.perf_counter()
    assert s1._has_samsung_edit(raw) is True
    assert time.perf_counter() - t < 0.5


# SEF 파서: JPEG 만 → PNG 뒤에 SEFT 꼬리가 있어도 False
def test_samsung_sef_png_is_ignored():
    raw = _png() + _sef_tail([(0xBA1, _SEF_EDIT)])
    assert s1._has_samsung_edit(raw) is False
    r = _run(raw, "image/png")
    assert "samsung:edit" not in r.raw_tags


# 카메라 EXIF + SEF 편집 → +1 대신 0 + 삼성 편집 문구, raw_tags 표시
def test_camera_with_samsung_edit_is_neutral():
    r = _run(_sef_jpeg([(0xBA1, _SEF_HASH), (0xBA1, _SEF_EDIT)], base=_jpeg(_CAMERA, _EXPOSURE)), "image/jpeg")
    assert (r.status_code, r.score_delta, r.detail) == (META_NEUTRAL, 0, DETAIL_SAMSUNG_EDIT)
    assert r.raw_tags["samsung:edit"] == "(있음)"
    assert r.camera_make == "Canon"


# 카메라 EXIF + Original_Path_Hash_Key 만 → +1 그대로, raw_tags 표시 없음
def test_camera_with_samsung_hash_only_is_plus_one():
    r = _run(_sef_jpeg([(0x1, _SEF_UTC), (0xBA1, _SEF_HASH)], base=_jpeg(_CAMERA, _EXPOSURE)), "image/jpeg")
    assert (r.status_code, r.detail) == (META_CAMERA, "카메라 촬영 정보 확인 (Canon EOS REBEL T3)")
    assert "samsung:edit" not in r.raw_tags


# C2PA 카메라 서명 + SEF 편집 → +1 그대로 (C2PA 경로는 바꾸지 않음)
def test_c2pa_camera_with_samsung_edit_is_plus_one(monkeypatch):
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", _store("digitalCapture")))
    r = _run(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=_jpeg(_CAMERA, _EXPOSURE)), "image/jpeg")
    assert (r.status_code, r.detail) == (META_CAMERA, "C2PA 서명: 카메라 촬영 원본")


# AI Software + SEF 편집 → -1 그대로 (-1 우선)
def test_ai_software_with_samsung_edit_is_minus_one():
    r = _run(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=_jpeg({**_CAMERA, 305: "Midjourney v6"}, _EXPOSURE)), "image/jpeg")
    assert (r.status_code, r.ai_tag_found) == (META_AI_SIGNATURE, "Midjourney")


# 카메라 EXIF + GIMP Software + SEF 편집 → 0 + Software 편집 문구 먼저
def test_camera_with_editing_and_samsung_edit_prefers_software_detail():
    r = _run(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=_jpeg({**_CAMERA, 305: "GIMP 2.10"}, _EXPOSURE)), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_EDITING_CAMERA)
    assert r.raw_tags["samsung:edit"] == "(있음)"


# 카메라 EXIF 없음 + SEF 편집 → 0 + 삼성 편집 문구 (기존 중립 문구 대신)
def test_no_camera_with_samsung_edit_is_neutral():
    r = _run(_sef_jpeg([(0xBA1, _SEF_EDIT)]), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_SAMSUNG_EDIT)


# SEF 편집 + 사람 칸(EXIF ImageDescription) AI 언급 → 삼성 편집 문구가 언급보다 먼저, ai_tag_found 는 남기지 않음
def test_samsung_edit_wins_over_mention():
    base = _jpeg({**_CAMERA, 270: "inspired by Midjourney art"}, _EXPOSURE)
    r = _run(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=base), "image/jpeg")
    assert (r.status_code, r.detail, r.ai_tag_found) == (META_NEUTRAL, DETAIL_SAMSUNG_EDIT, None)


# SEF 편집 + 약한 키워드 충돌(카메라 + Software "FireFly 8SE") → 충돌 문구가 먼저
def test_samsung_edit_with_weak_conflict_keeps_conflict_detail():
    r = _run(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=_jpeg({**_CAMERA, 305: "FireFly 8SE"}, _EXPOSURE)), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_WEAK_CONFLICT)


# SEF 편집 + 파싱 오류(깨진 EXIF 바이트) → 파싱 오류 문구가 먼저
@pytest.mark.filterwarnings("ignore:Corrupt EXIF data")
def test_samsung_edit_with_parse_error_keeps_parse_error_detail():
    r = analyze_metadata(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=_jpeg(_CAMERA, _EXPOSURE)), b"garbage", "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_PARSE_ERROR)


# SEF 편집 + C2PA 있음(카메라 서명 아님) → 삼성 편집 문구가 "C2PA 정보 있음" 보다 먼저
def test_samsung_edit_wins_over_c2pa_present(monkeypatch):
    plain = {"active_manifest": "urn:a", "manifests": {"urn:a": _m([("c2pa.edited", "composite")])}}
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", plain))
    r = _run(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=_jpeg(_CAMERA, _EXPOSURE)), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_SAMSUNG_EDIT)


# SEF 파서: 음수 블록은 건너뜀
# 1. 표 뒤 여유(pad 32, 크기 범위 안)에 가짜 블록(앞 4바이트 + 이름 길이 24 + 편집 이름)을 넣고
#    offset = 표 시작 + 40 → 블록 = -40 → 검사가 없으면 Python 음수 인덱스로 가짜 블록을 읽어 True 가 됨
def test_samsung_sef_negative_block_is_skipped():
    raw = bytearray(_sef_jpeg([(0x1, _SEF_UTC)], pad=32))
    fake = len(raw) - 8 - 32
    raw[fake:fake + 32] = b"\x00\x00\xa1\x0b" + struct.pack("<I", len(_SEF_EDIT)) + _SEF_EDIT
    start = raw.rindex(b"SEFH")
    struct.pack_into("<I", raw, start + 12 + 4, start - (fake - len(raw)))
    assert start - struct.unpack_from("<I", raw, start + 16)[0] == -40
    assert s1._has_samsung_edit(bytes(raw)) is False


# ── Credit AI 편집 표시 (이슈 #94) ─────────────────────────

# XMP photoshop:Credit 요소 / 속성
# 1. value 를 그대로 넣음 → 앞뒤 공백·대소문자 변형도 이 함수로 만듦
# 2. dst 를 주면 같은 rdf:Description 에 IPTC DigitalSourceType 요소도 넣음 (애플·구글 실제 구성 흉내)
def _credit_xmp(value: str, dst: str | None = None) -> str:
    extra = f"<Iptc4xmpExt:DigitalSourceType>{_IPTC}{dst}</Iptc4xmpExt:DigitalSourceType>" if dst else ""
    return _XMP_HEAD + f"<photoshop:Credit>{value}</photoshop:Credit>" + extra + _XMP_TAIL


def _credit_attr_xmp(value: str, dst: str | None = None) -> str:
    attrs = f' photoshop:Credit="{value}"'
    if dst:
        attrs += f' Iptc4xmpExt:DigitalSourceType="{_IPTC}{dst}"'
    return _XMP_HEAD.replace("<rdf:Description>", f"<rdf:Description{attrs}>") + _XMP_TAIL


# IPTC IIM 필드 하나 (1C, 레코드, 데이터셋, 길이(2, BE), 값) / length 를 주면 실제 길이 대신 그 값을 적음
def _iim(dataset: int, value: bytes, length: int | None = None) -> bytes:
    return b"\x1c\x02" + bytes([dataset]) + struct.pack(">H", len(value) if length is None else length) + value


# JPEG 의 SOI 바로 뒤에 APP13(Photoshop 3.0 / 8BIM 0x0404 = IPTC IIM) 끼워 넣기
def _with_iim(jpeg: bytes, iptc: bytes) -> bytes:
    res = b"8BIM" + struct.pack(">H", 0x0404) + b"\x00\x00" + struct.pack(">I", len(iptc)) + iptc + (b"\x00" if len(iptc) % 2 else b"")
    body = b"Photoshop 3.0\x00" + res
    return jpeg[:2] + b"\xff\xed" + struct.pack(">H", len(body) + 2) + body + jpeg[2:]


_CANON_PLUS = (META_CAMERA, 5, "카메라 촬영 정보 확인 (Canon EOS R5)")


# 회귀: Credit + IPTC DST composite → 지금처럼 -1 + "IPTC 표시: AI 합성·편집 이미지"
# 1. 애플형: Credit "Apple Photos Clean Up" + DST, 카메라 정보 없음 (Make·Model·GPS 지워짐)
# 2. 구글형: Credit "Edited with Google AI" + DST + 카메라 EXIF
# 3. DST 속성형 + Credit 속성형
@pytest.mark.parametrize("raw", [
    _plain_jpeg(xmp=_credit_xmp("Apple Photos Clean Up", "compositeWithTrainedAlgorithmicMedia")),
    _canon_jpeg(xmp=_credit_xmp("Edited with Google AI", "compositeWithTrainedAlgorithmicMedia")),
    _canon_jpeg(xmp=_credit_attr_xmp("Edited with Google AI", "compositeWithTrainedAlgorithmicMedia")),
], ids=["apple", "google_camera", "attr"])
def test_credit_with_dst_is_still_minus_one(raw):
    r = _run(raw, "image/jpeg")
    assert (r.status_code, r.score_delta, r.detail) == (META_AI_SIGNATURE, -15, DETAIL_IPTC_AI_COMPOSITE)


# Credit 만(DST 없음) + 카메라 EXIF → +1 대신 0 + Credit 카메라 문구, raw_tags 에 맞은 문구
# 1. 요소형·속성형·IIM 2:110, 대소문자·앞뒤 공백 변형, Made with / Made by 표기 둘 다
@pytest.mark.parametrize("raw, credit", [
    (_canon_jpeg(xmp=_credit_xmp("Apple Photos Clean Up")), "Apple Photos Clean Up"),
    (_canon_jpeg(xmp=_credit_xmp("Edited with Google AI")), "Edited with Google AI"),
    (_canon_jpeg(xmp=_credit_xmp("Made with Google AI")), "Made with Google AI"),
    (_canon_jpeg(xmp=_credit_xmp("Made by Google AI")), "Made by Google AI"),
    (_canon_jpeg(xmp=_credit_xmp("  EDITED WITH GOOGLE AI ")), "EDITED WITH GOOGLE AI"),
    (_canon_jpeg(xmp=_credit_attr_xmp("apple photos clean up")), "apple photos clean up"),
    (_with_iim(_canon_jpeg(), _iim(110, b"Edited with Google AI")), "Edited with Google AI"),
    (_with_iim(_canon_jpeg(), _iim(25, b"tag") + _iim(110, b"Apple Photos Clean Up")), "Apple Photos Clean Up"),
], ids=["apple", "google_edited", "google_made_with", "google_made_by", "case_space", "attr", "iim", "iim_second_field"])
def test_credit_only_with_camera_is_neutral(raw, credit):
    r = _run(raw, "image/jpeg")
    assert (r.status_code, r.score_delta, r.detail) == (META_NEUTRAL, 0, DETAIL_CREDIT_AI_EDIT_CAMERA)
    assert r.raw_tags["credit"] == credit
    assert r.camera_make == "Canon"


# Credit 만 + 카메라 정보 없음 → 0 + Credit 기본 문구 (JPEG XMP·IIM, PNG iTXt XMP)
@pytest.mark.parametrize("raw, mime", [
    (_plain_jpeg(xmp=_credit_xmp("Apple Photos Clean Up")), "image/jpeg"),
    (_with_iim(_plain_jpeg(), _iim(110, b"Made with Google AI")), "image/jpeg"),
    (_png_with_chunks(_itxt("XML:com.adobe.xmp", _credit_xmp("Edited with Google AI"), compress=False)), "image/png"),
], ids=["jpeg_xmp", "jpeg_iim", "png_xmp"])
def test_credit_only_without_camera_is_neutral(raw, mime):
    r = _run(raw, mime)
    assert (r.status_code, r.score_delta, r.detail) == (META_NEUTRAL, 0, DETAIL_CREDIT_AI_EDIT)


# 오탐 방지: 비슷한 문구·다른 칸 + 카메라 → +1 그대로, 맞지 않는 Credit 은 raw_tags 에 원문 없이 "(있음)"
@pytest.mark.parametrize("raw, credit_tag", [
    (_canon_jpeg(xmp=_credit_xmp("Photo by Apple Kim")), "(있음)"),
    (_canon_jpeg(xmp=_credit_xmp("Google AI team")), "(있음)"),
    (_canon_jpeg(xmp=_credit_xmp("Apple Photos Clean Up v2")), "(있음)"),
    (_canon_jpeg(xmp=_credit_xmp("Edited with Google AI Studio")), "(있음)"),
    (_with_iim(_canon_jpeg(), _iim(110, b"Photo by Apple Kim")), "(있음)"),
    (_canon_jpeg(xmp=_XMP_HEAD + "<x:CreditLine>Edited with Google AI</x:CreditLine>" + _XMP_TAIL), None),
    (_canon_jpeg(xmp=_XMP_HEAD + "<dc:description>Edited with Google AI</dc:description>" + _XMP_TAIL), None),
    (_with_iim(_canon_jpeg(), _iim(120, b"Edited with Google AI")), None),
], ids=["apple_kim", "google_team", "clean_up_v2", "ai_studio", "iim_apple_kim", "credit_line", "description", "iim_caption"])
def test_credit_lookalikes_keep_plus_one(raw, credit_tag):
    r = _run(raw, "image/jpeg")
    assert (r.status_code, r.score_delta, r.detail) == _CANON_PLUS
    assert r.raw_tags.get("credit") == credit_tag


# 우선순위: Software 편집 → 삼성 SEF → Credit → 언급, C2PA 카메라 서명 +1 은 그대로
def test_credit_priority_after_editing_and_samsung(monkeypatch):
    xmp = _credit_xmp("Edited with Google AI")
    r = _run(_canon_jpeg(xmp=xmp, software="GIMP 2.10"), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_EDITING_CAMERA)

    r = _run(_sef_jpeg([(0xBA1, _SEF_EDIT)], base=_canon_jpeg(xmp=xmp)), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_SAMSUNG_EDIT)

    r = _run(_canon_jpeg(xmp=xmp, description="inspired by Midjourney art"), "image/jpeg")
    assert (r.status_code, r.detail, r.ai_tag_found) == (META_NEUTRAL, DETAIL_CREDIT_AI_EDIT_CAMERA, None)

    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", _store("digitalCapture")))
    r = _run(_canon_jpeg(xmp=xmp), "image/jpeg")
    assert (r.status_code, r.detail) == (META_CAMERA, "C2PA 서명: 카메라 촬영 원본")


# Credit 문구가 화면(frontend lib/verdict.ts)의 다른 갈래에 걸리지 않는지
# 1. verdict.ts 는 "카메라 촬영 정보는 있지만" 이 있으면 편집 프로그램 문장, "편집 프로그램"·"삼성 갤러리 편집기"·"C2PA"·"정보 없음" 으로
#    시작하면 각자의 문장을 띄움 → Credit 문구 두 개에 이 표현이 없어야 일반 문장이 나옴
def test_credit_detail_avoids_frontend_phrases():
    for detail in (DETAIL_CREDIT_AI_EDIT, DETAIL_CREDIT_AI_EDIT_CAMERA):
        assert "카메라 촬영 정보는 있지만" not in detail
        assert not detail.startswith(("편집 프로그램", "삼성 갤러리 편집기", "C2PA", "정보 없음"))


# IIM 2:110 이 두 번 있으면 Pillow 가 list 로 돌려줌 → 둘 다 확인 (첫 값이 사람 이름, 둘째가 AI 편집 문구)
def test_iim_credit_repeated_field():
    iptc = _iim(110, b"Photo by Kim") + _iim(110, b"Made with Google AI")
    r = _run(_with_iim(_canon_jpeg(), iptc), "image/jpeg")
    assert (r.status_code, r.score_delta, r.detail) == (META_NEUTRAL, 0, DETAIL_CREDIT_AI_EDIT_CAMERA)
    assert r.raw_tags["credit"] == "Made with Google AI"


# MPO(갤럭시·아이폰 여러 장 JPEG, Pillow 의 JpegImageFile 하위 클래스) 의 IIM Credit 도 읽음
def test_mpo_iim_credit_is_neutral():
    exif = Image.Exif()
    exif[271] = "Canon"
    exif[272] = "Canon EOS R5"
    exif.get_ifd(EXIF_IFD)[0x829A] = 1 / 250
    buf = io.BytesIO()
    _pixels().save(buf, format="MPO", save_all=True, append_images=[_pixels()], exif=exif.tobytes())
    raw = _with_iim(buf.getvalue(), _iim(110, b"Apple Photos Clean Up"))
    assert Image.open(io.BytesIO(raw)).format == "MPO"
    r = _run(raw, "image/jpeg")
    assert (r.status_code, r.score_delta, r.detail) == (META_NEUTRAL, 0, DETAIL_CREDIT_AI_EDIT_CAMERA)


# WEBP 의 XMP Credit + 카메라 EXIF → 0 + Credit 카메라 문구 (WEBP 는 IIM 이 없어 XMP 만 확인)
def test_webp_xmp_credit_is_neutral():
    exif = Image.Exif()
    exif[271] = "Canon"
    exif[272] = "Canon EOS R5"
    exif.get_ifd(EXIF_IFD)[0x829A] = 1 / 250
    buf = io.BytesIO()
    _pixels().save(buf, format="WEBP", exif=exif.tobytes(), xmp=_credit_xmp("Edited with Google AI").encode("utf-8"))
    r = _run(buf.getvalue(), "image/webp")
    assert (r.status_code, r.score_delta, r.detail) == (META_NEUTRAL, 0, DETAIL_CREDIT_AI_EDIT_CAMERA)


# 카메라 없음 + C2PA 있음(카메라 서명 아님) + Credit → Credit 문구가 "C2PA 정보 있음" 보다 먼저
def test_credit_wins_over_c2pa_present(monkeypatch):
    plain = {"active_manifest": "urn:a", "manifests": {"urn:a": _m([("c2pa.edited", "composite")])}}
    monkeypatch.setattr(s1, "_read_c2pa", lambda raw, mime: ("present", plain))
    r = _run(_plain_jpeg(xmp=_credit_xmp("Edited with Google AI")), "image/jpeg")
    assert (r.status_code, r.detail) == (META_NEUTRAL, DETAIL_CREDIT_AI_EDIT)


# Credit 정규식 공격 입력 (공백 채움) → 함수 직접·압축 iTXt PNG 모두 3초 안, 예외 없음
def test_credit_regex_worst_case():
    for xmp in (":Credit>" + " " * 250_000, (":Credit>" + " " * 600) * 400, ((":Credit>" + "a" * 52) * 5000)):
        xmp = xmp[: s1.MAX_XMP_CHARS]
        t = time.perf_counter()
        assert s1._credit_ai_edit(xmp, None)[0] is None
        assert time.perf_counter() - t < 3.0
    raw = _png_with_chunks(_itxt("XML:com.adobe.xmp", ":Credit>" + " " * 250_000, compress=True))
    t = time.perf_counter()
    r = analyze_metadata(raw, None, "image/png")
    assert time.perf_counter() - t < 3.0
    assert r.status_code == META_NEUTRAL


# 깨진·큰 IIM → 예외 없음·빠름·카메라 +1 그대로, 파싱 오류로 세지 않음
# 1. 확장 길이 표시(0x8000 비트)로 Pillow 가 OSError 를 내는 경우
# 2. 길이 값이 실제보다 큰 2:110, 넘친 끝이 다음 필드 끝과 맞음 → Pillow 는 예외 없이 뒤 필드 바이트까지 값으로 읽음
#    → 값이 "문구 + 뒤 바이트" 라 정확 일치가 아님 → +1, raw_tags 는 "(있음)"
# 3. 길이 값이 실제보다 큰 2:110, 넘친 끝이 다음 필드 중간 → Pillow 가 예외(SyntaxError)를 냄
# 4. 필드 3000개(약 45KB)
_IIM_NEXT = _iim(25, b"x" * 30)


@pytest.mark.parametrize("iptc, credit_tag", [
    (b"\x1c\x02\x6e\xff\xff" + b"z" * 10, None),
    (_iim(110, b"Edited with Google AI", length=21 + len(_IIM_NEXT)) + _IIM_NEXT, "(있음)"),
    (_iim(110, b"Edited with Google AI", length=40) + _IIM_NEXT, None),
    (b"".join(_iim(25, b"x" * 10) for _ in range(3000)) + _iim(110, b"Photo by Kim"), "(있음)"),
], ids=["extended_length", "length_swallows_next", "length_misaligned", "many_fields"])
def test_broken_or_large_iim_keeps_plus_one(iptc, credit_tag):
    raw = _with_iim(_canon_jpeg(), iptc)
    t = time.perf_counter()
    r = _run(raw, "image/jpeg")
    assert time.perf_counter() - t < 1.0
    assert (r.status_code, r.score_delta, r.detail) == _CANON_PLUS
    assert r.raw_tags.get("credit") == credit_tag


# 위 테스트의 전제 확인: Pillow 가 실제로 예외를 내는 경우와 뒤 바이트까지 읽는 경우가 둘 다 나옴
# 1. Pillow 를 올려서 동작이 바뀌면 이 테스트가 먼저 알려 줌 → 위 테스트가 의도한 경로를 계속 지나는지 확인
def test_iim_pillow_behaviour_premise():
    from PIL import IptcImagePlugin

    def read(iptc: bytes):
        return IptcImagePlugin.getiptcinfo(Image.open(io.BytesIO(_with_iim(_canon_jpeg(), iptc))))

    for bad in (b"\x1c\x02\x6e\xff\xff" + b"z" * 10, _iim(110, b"Edited with Google AI", length=40) + _IIM_NEXT):
        with pytest.raises(Exception):
            read(bad)
    info = read(_iim(110, b"Edited with Google AI", length=21 + len(_IIM_NEXT)) + _IIM_NEXT)
    assert info[(2, 110)] == b"Edited with Google AI" + _IIM_NEXT
