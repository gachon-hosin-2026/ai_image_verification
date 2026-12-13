# Stage 1 — EXIF·C2PA 메타데이터 분석 코드
# 1. 원본 바이트를 읽기만 해서 C2PA 서명 → PNG 텍스트·XMP → EXIF 순서로 AI 도구·카메라 흔적을 찾음 → 결과는 status_code(-1/0/+1)로 Stage 4 에 들어감
# 2. 찾은 흔적을 score_delta·detail 로 바꿈 → Stage 5 내역서(breakdown) 4번째 줄 "EXIF 메타데이터" 에 표시됨
# 3. 아무 정보도 없으면 무조건 중립(0점). 카카오톡·인스타는 EXIF 를 지우기 때문에 감점하면 진짜 사진이 억울해짐
# 4. 어떤 입력이 와도 예외를 밖으로 던지지 않음 → 파싱 오류는 중립 처리라서 분석 전체가 멈추지 않음
# 5. 이 파일이 직접 하는 반복·정규식·압축 해제에는 모두 상한이 있음 → 공격용 파일(ReDoS·압축폭탄·APNG 프레임 폭탄)로 서버를 오래 붙잡지 못함
#    (c2pa Reader 는 PNG·WEBP 청크 수만 미리 제한하고, JPEG 은 측정상 빨라서 제한하지 않음)
from __future__ import annotations

import io
import json
import re
import struct
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterator

from PIL import Image, IptcImagePlugin, JpegImagePlugin

# meta_status_code 규칙 (-1 / 0 / +1)
# 1. -1 = 기계 칸(EXIF Software·XMP CreatorTool·PNG 생성 도구 키)의 AI 도구 흔적, 또는 C2PA·IPTC AI 생성 표시 → Stage 4 에서 AI 쪽 근거
# 2.  0 = 중립 (정보 없음·SNS 재전송·편집 흔적·Credit AI 편집 표시·파싱 오류·사람 칸 언급·Software 단어 충돌·C2PA 서명 실패·읽기 실패·원격 정보) → 감점 금지
# 3. +1 = 실제 카메라 촬영 정보(EXIF, Software 편집 프로그램·삼성 갤러리 편집 흔적·Credit AI 편집 표시 없음) 또는 C2PA 카메라 촬영 서명 → 실사 쪽 근거 (약하게)
META_AI_SIGNATURE = -1
META_NEUTRAL = 0
META_CAMERA = 1

# status_code → 내역서 점수 (팀에서 정하면 바꿀 값)
# 1. AI 표시는 일부러 남기는 강한 증거라서 크게 감점
# 2. 카메라 EXIF 는 위조가 쉬워서 가점을 작게 줌
# 3. 중립은 항상 0 → EXIF 가 없다고 감점하지 않음
SCORE_DELTA: dict[int, int] = {
    META_AI_SIGNATURE: -15,
    META_NEUTRAL: 0,
    META_CAMERA: 5,
}

# 내역서 detail 문구 (한국어 한 줄)
# 1. 0 일 때 여러 문구가 해당하면 _neutral_detail 의 우선순위로 하나만 고름
DETAIL_NEUTRAL = "정보 없음 (SNS 재압축 가능성으로 중립 처리)"
DETAIL_PARSE_ERROR = "메타데이터를 읽지 못함 (중립 처리)"
DETAIL_EDITING = "편집 프로그램 사용 흔적 (중립 처리)"
DETAIL_EDITING_CAMERA = "편집 프로그램 사용 흔적 (카메라 촬영 정보는 있지만 가점하지 않음, 중립 처리)"
DETAIL_SAMSUNG_EDIT = "삼성 갤러리 편집기로 편집된 사진 (편집 종류는 파일에 없음, 중립 처리)"
DETAIL_CREDIT_AI_EDIT = "AI 편집 표시(Credit) 있음, 표준 AI 표시는 없음 (중립 처리)"
# Credit 카메라 문구는 "카메라 촬영 정보는 있지만" 대신 "카메라 기록이 있어도" 를 씀
# 1. frontend lib/verdict.ts 가 '카메라 촬영 정보는 있지만' 이 들어 있으면 편집 프로그램 문장을 띄움 → Credit 사진에 틀린 문장이 나오지 않게
DETAIL_CREDIT_AI_EDIT_CAMERA = "AI 편집 표시(Credit) 있음, 표준 AI 표시는 없음 (카메라 기록이 있어도 가점하지 않음, 중립 처리)"
DETAIL_MENTION = "설명에 AI 도구 이름 언급 (참고, 중립)"
DETAIL_WEAK_CONFLICT = "프로그램 이름에 AI 도구와 같은 단어 (참고, 중립)"
DETAIL_C2PA_AI = "C2PA 서명: AI 생성 이미지로 표시됨"
DETAIL_C2PA_AI_COMPOSITE = "C2PA 서명: AI 합성·편집 이미지로 표시됨"
DETAIL_C2PA_CAMERA = "C2PA 서명: 카메라 촬영 원본"
DETAIL_C2PA_CAMERA_UNTRUSTED = "C2PA 서명: 카메라 촬영 원본 (인증서 신뢰 목록 미확인)"
DETAIL_C2PA_INVALID = "C2PA 서명 검증 실패 (중립 처리)"
DETAIL_C2PA_READ_ERROR = "C2PA 읽기 실패 (중립 처리)"
DETAIL_C2PA_REMOTE = "C2PA 원격 정보 (오프라인이라 확인 안 함, 중립)"
DETAIL_C2PA_PRESENT = "C2PA 정보 있음 (중립 처리)"
DETAIL_IPTC_AI = "IPTC 표시: AI 생성 이미지"
DETAIL_IPTC_AI_COMPOSITE = "IPTC 표시: AI 합성·편집 이미지"

# 입력 크기 상한 (공격용 파일 방어)
# 1. XMP 는 256KB, 그 밖의 텍스트는 64KB 에서 자르고 검사 → 정규식 시간이 입력 크기에 묶임
# 2. PNG 텍스트 청크: 압축 해제는 청크당 1MB 까지, 청크 64개까지, 합계가 4MB 를 넘은 뒤의 청크는 읽지 않음(마지막 한 청크만큼은 넘을 수 있음)
# 3. PNG 청크 순회는 20만 개까지 → 길이 0 청크를 잔뜩 넣은 파일도 금방 끝남
# 4. 위 상한에 걸려 읽지 않은 것이 있으면 파싱 오류로 표시 → 상한 뒤에 숨긴 정보를 "없음" 으로 넘기지 않음
# 5. PNG·WEBP 청크가 1만 개를 넘으면 c2pa Reader 를 부르지 않음 → Reader 시간이 청크 수에 비례(30만 개 약 4~5초)
#    JPEG 은 APP 세그먼트 30만 개도 0.04초라 제한 없음 (c2pa-python 0.39 에서 측정)
MAX_XMP_CHARS = 256 * 1024
MAX_TEXT_CHARS = 64 * 1024
MAX_PNG_INFLATE = 1024 * 1024
MAX_PNG_TEXT_CHUNKS = 64
MAX_PNG_TEXT_TOTAL = 4 * 1024 * 1024
MAX_PNG_CHUNKS = 200_000
MAX_C2PA_CONTAINER_CHUNKS = 10_000
RAW_TAG_MAX_LEN = 200  # raw_tags 값 최대 길이 (디버깅용이라 짧게)
NAME_MAX_LEN = 200     # 회사 이름·CreatorTool 처럼 짧은 이름을 비교·저장할 때 자르는 길이


# AI 도구 키워드 정규식 만들기
# 1. 앞뒤에 영문·숫자가 붙어 있으면 다른 단어로 봄 → "fluxcapacitor" 가 FLUX 로 오탐되지 않음
# 2. 두 단어 키워드는 사이에 공백·점·하이픈·밑줄을 허용 → "stable-diffusion", "Leonardo.Ai" 도 찾음
# 3. 패턴을 (?:…) 로 묶음 → "a|b" 처럼 여러 형태를 넣어도 모든 형태에 단어 경계가 걸림
def _word(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z0-9])(?:{pattern})(?![a-z0-9])")


# 강한 AI 키워드
# 1. 기계 칸에서 찾으면 카메라 정보와 상관없이 -1 / 사람 칸에서 찾으면 판정은 그대로 두고 "언급" 참고 문구만
# 2. 짧거나 흔한 단어(leonardo·playground·krea·imagen·gemini·firefly·flux)는 "leonardo.ai", "google imagen", "gemini 2",
#    "adobe firefly", "flux.1" 처럼 묶은 형태로만 → "Leonardo da Vinci" 같은 글에 걸리지 않음
# 3. trainedalgorithmicmedia 만 경계 없이 부분 일치 → "compositeWithTrainedAlgorithmicMedia"(IPTC 값) 안에서도 찾음
_AI_STRONG: tuple[tuple[re.Pattern[str], str], ...] = (
    (_word("midjourney"), "Midjourney"),
    (_word("nijijourney"), "Nijijourney"),
    (_word(r"stable[\s._-]*diffusion"), "Stable Diffusion"),
    (_word("comfyui"), "ComfyUI"),
    (_word("automatic1111"), "AUTOMATIC1111"),
    (_word("novelai"), "NovelAI"),
    (_word("dall-e"), "DALL-E"),
    (_word("ideogram"), "Ideogram"),
    (_word("dreamina"), "Dreamina"),
    (_word("fooocus"), "Fooocus"),
    (_word("invokeai"), "InvokeAI"),
    (_word(r"leonardo[\s._-]*ai"), "Leonardo.Ai"),
    (_word(r"playground[\s._-]*ai"), "Playground AI"),
    (_word(r"krea[\s._-]*ai"), "Krea AI"),
    (_word(r"google[\s._-]*imagen|imagen[\s._-]*\d"), "Imagen"),
    (_word(r"google[\s._-]*gemini|gemini[\s._-]*\d"), "Gemini"),
    (_word(r"adobe[\s._-]*firefly"), "Adobe Firefly"),
    (_word(r"flux[._-]?1(?:[\s._-]*(?:dev|schnell|pro|kontext))?"), "FLUX"),
    (re.compile("trainedalgorithmicmedia"), "trainedAlgorithmicMedia"),
)

# 약한 AI 키워드 (일반 단어·실제 기기 이름과 겹침)
# 1. 기계 칸에서만 확인 → 사람 칸에서는 "언급" 으로도 쓰지 않음 ("A firefly at dusk" 등)
# 2. EXIF Software 는 카메라 정보(Make·Model·노출)가 있으면 -1 대신 0 + "같은 단어" 참고 문구 → "FireFly 8SE" 액션캠 같은 실제 기기 보호
_AI_WEAK: tuple[tuple[re.Pattern[str], str], ...] = (
    (_word("firefly"), "Firefly"),
    (_word("flux"), "FLUX"),
    (_word("grok"), "Grok"),
    (_word(r"ai[\s._-]*generated"), "AI generated"),
)

# 편집 프로그램 키워드 (찾아도 중립 유지, detail 에만 표시)
# 1. EXIF Software 에서만 확인 → 편집만으로는 감점하지 않고, 카메라 촬영 정보가 있어도 +1 을 주지 않음
#    (GIMP·Lightroom 으로 다시 저장한 사진은 카메라 EXIF 가 남아 있어도 촬영 원본이 아님 → 실사 근거로 쓰지 않음)
_EDITING_KEYWORDS: tuple[re.Pattern[str], ...] = tuple(
    _word(k) for k in ("photoshop", "lightroom", "snapseed", "gimp", "picsart", "vsco", "pixelmator", "affinity")
)

# 삼성 갤러리 편집 흔적 (JPEG 파일 끝 SEF 영역)
# 1. 갤러리 편집기로 저장하면 EXIF 는 원본 그대로(Make samsung·Model·노출, Software = 펌웨어) → EXIF 만 보면 +1 이 나옴
#    → SEF 항목 이름에 PhotoEditor_Re_Edit_Data 가 있으면 편집 흔적으로 보고 +1 을 주지 않음 (점수는 중립 0)
# 2. 측정: S21+ 갤러리 편집본 3/3 에 있음, 같은 폰 원본 8장(real_phone 3·줌 5)·공개 삼성 S7·S8·Note8 원본에는 없음
#    실제 파일 14장 모두 끝 크기 값 = 항목 표 크기 = 12 + 12×항목 수 (24~84바이트)
# 3. 한계: 카톡 등으로 다시 보내면 SEF 가 지워져 표시 없음 / 표본은 S21+ AI 지우개 3장뿐 / 다른 SEF 항목(Image_UTC_Data 등)은 판정에 안 씀
# 4. 종류 번호 0xba1 을 PhotoEditor_Re_Edit_Data 와 Original_Path_Hash_Key 가 같이 씀 → 종류 번호가 아니라 이름으로만 비교
# 5. 항목 블록은 표보다 수 MB 앞에 있을 수 있음(공개 S8 18.4MB·Note8 4.2MB, 듀얼샷 이미지 내장) → offset 에는 상한을 두지 않음
_SEF_TAIL = b"SEFT"
_SEF_HEAD = b"SEFH"
_SEF_EDIT_NAME = b"PhotoEditor_Re_Edit_Data"
MAX_SEF_ENTRIES = 64
MAX_SEF_NAME_LEN = 256

# Credit 칸의 AI 편집 문구 (XMP photoshop:Credit, IPTC IIM 2:110 Credit)
# 1. 애플 사진 Clean Up = "Apple Photos Clean Up", 구글 Magic Eraser 등 = "Edited with Google AI" / "Made with Google AI"
#    → 보통 IPTC DigitalSourceType composite 와 같이 들어가서 이미 -1. DST 가 지워지고 Credit 만 남으면 카메라 +1 을 주지 않음 (점수는 중립 0)
# 2. Credit 은 사람이 쓰는 칸 → -1 근거로 쓰지 않음. 앞뒤 공백 제거·소문자 후 정확히 같을 때만 → "Photo by Apple Kim" 같은 글은 무시
# 3. 공개 문서 필드 구성 기준, 실제 기기 표본 없음 (공개 포렌식 분석·구글 블로그·9to5google)
#    IPTC 기사는 Made with, 9to5google 은 Made by 로 표기가 갈림 → 둘 다 넣음
_CREDIT_AI_EDIT_VALUES = frozenset({
    "apple photos clean up",
    "edited with google ai",
    "made with google ai",
    "made by google ai",
})
_IIM_CREDIT = (2, 110)  # IPTC IIM 레코드 2·데이터셋 110 = Credit (Pillow getiptcinfo 키)

# PNG·XMP 텍스트 칸 분류 (PNG 키는 소문자)
# 1. 기계 칸 = 생성 도구가 자동으로 쓰는 PNG 키(parameters·prompt·workflow·software) → 강한+약한 키워드·구조 판정으로 -1 가능
# 2. 그 밖의 PNG 키(comment·description·title 등)는 사람 칸 → -1 근거로 쓰지 않고 "언급" 참고 문구만
# 3. XMP 를 담는 키 이름은 PNG 청크("XML:com.adobe.xmp")와 Pillow info("xmp") 두 가지
_PNG_MACHINE_KEYS = ("parameters", "prompt", "workflow", "software")
_COMFY_KEYS = ("prompt", "workflow")
_XMP_PNG_KEY = "xml:com.adobe.xmp"
_XMP_INFO_KEYS = ("xmp", "XML:com.adobe.xmp")

# XMP 값 꺼내는 정규식
# 1. 이름 바로 앞이 "<" 또는 ":" 일 때만 인정 → 태그·속성 이름 자리만 보고, 사람이 쓴 dc:description 본문 속 같은 글자는 무시
# 2. 값은 공백·"<"·">" 가 아닌 글자로 시작하고 최대 512자 → 닫는 기호가 없는 공격용 XMP 에서도 되돌아가기가 짧아 선형 시간
# 3. IPTC DigitalSourceType: 속성(="URL"), 요소(>URL<), rdf:resource="URL" 세 형태 / xmp:CreatorTool·photoshop:Credit: 속성·요소 두 형태
_XMP_DST_RE = re.compile(
    r"""(?<=[<:])DigitalSourceType(?:\s*=\s*["']([^"'<>]{1,512})["']|\s*>\s*([^<>\s]{1,512})\s*<|\s+rdf:resource\s*=\s*["']([^"'<>]{1,512})["'])""",
    re.IGNORECASE,
)
_XMP_CREATOR_TOOL_RE = re.compile(
    r"""(?<=[<:])CreatorTool(?:\s*=\s*["']([^"'<>]{1,512})["']|\s*>\s*([^<>\s][^<>]{0,511})<)""",
    re.IGNORECASE,
)
# 4. photoshop:Credit: CreatorTool 과 같은 모양(속성·요소 두 형태) → 이름 바로 뒤가 = 또는 > 일 때만이라 CreditLine 같은 다른 이름은 안 걸림
_XMP_CREDIT_RE = re.compile(
    r"""(?<=[<:])Credit(?:\s*=\s*["']([^"'<>]{1,512})["']|\s*>\s*([^<>\s][^<>]{0,511})<)""",
    re.IGNORECASE,
)

# EXIF 태그 번호
# 1. IFD0 = Make·Model·Software·ImageDescription / Exif IFD(0x8769) 안 = 노출 정보·UserComment
_TAG_IMAGE_DESCRIPTION = 0x010E
_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_SOFTWARE = 0x0131
_TAG_EXIF_IFD = 0x8769
_TAG_EXPOSURE_TIME = 0x829A
_TAG_ISO = 0x8827
_TAG_USER_COMMENT = 0x9286

# raw_tags 에 넣어도 되는 EXIF 태그 (allowlist)
# 1. 촬영 조건·기기 종류만 → Artist·Copyright·일련번호·소유자 이름·UserComment 원문·GPS 같은 개인정보는 처음부터 넣지 않음
# 2. (IFD0 태그, Exif IFD 태그) 로 나눔 → 노출 정보는 Exif IFD(0x8769) 안에 있음
_RAW_IFD0_TAGS = {_TAG_MAKE: "Make", _TAG_MODEL: "Model", _TAG_SOFTWARE: "Software"}
_RAW_EXIF_TAGS = {
    0xA434: "LensModel",
    0x9003: "DateTimeOriginal",
    _TAG_EXPOSURE_TIME: "ExposureTime",
    _TAG_ISO: "ISOSpeedRatings",
    0x829D: "FNumber",
    0x920A: "FocalLength",
}

# IPTC digitalSourceType 값 (URL 의 마지막 부분, 소문자) — C2PA·XMP 공통
# 1. trainedAlgorithmicMedia = AI 생성 / compositeWithTrainedAlgorithmicMedia = AI 합성·편집 → 둘 다 -1, 문구만 다름
# 2. digitalCapture = 카메라 촬영 → C2PA 에서만 +1 근거 (XMP 는 위조가 쉬워 쓰지 않음)
_SRC_AI = "trainedalgorithmicmedia"
_SRC_AI_COMPOSITE = "compositewithtrainedalgorithmicmedia"
_AI_SOURCES = {_SRC_AI, _SRC_AI_COMPOSITE}
_C2PA_CAPTURE_SOURCE = "digitalcapture"
_C2PA_ACTION_LABELS = {"c2pa.actions", "c2pa.actions.v2"}

# C2PA 이전 단계(ingredient) 추적 규칙
# 1. parentOf(원본→편집본)·componentOf(합성 재료)만 따라감 → inputTo(참고 자료)는 결과물에 섞인 게 아니라서 제외
# 2. 너비 우선(BFS) + 최대 16단계 + 방문 기록 → 가장 가까운 경로로 먼저 방문하고, 순환·너무 긴 체인에서도 반드시 끝남
_C2PA_FOLLOW_RELATIONSHIPS = {"parentof", "componentof"}
_C2PA_MAX_DEPTH = 16

# "신뢰 관련" 검증 코드 (실패로 세지 않음)
# 1. 신뢰 목록(trust list)을 넣지 않았고 OCSP 도 껐기 때문에 정상 서명도 이 코드가 나옴 → 위조·변조와 구분
# 2. 이 밖의 실패 코드(claimSignature.mismatch, assertion.*.mismatch 등)는 "서명 실패"
_C2PA_TRUST_CODES = {"signingcredential.untrusted", "timestamp.untrusted"}
_C2PA_TRUST_SUFFIXES = (".ocsp.skipped",)

# C2PA 생성기 이름 → 짧은 회사 이름 (ai_tag_found·detail 표시용, 위에서부터 먼저 맞는 것 사용)
# 1. claim_generator_info[].name 또는 claim_generator 글자에서 찾음 → 못 찾으면 "C2PA"
# 2. meta 는 뒤에 data 가 붙으면 제외 → "metadata", "meta-data" 를 Meta 로 보지 않음
_C2PA_VENDORS: tuple[tuple[re.Pattern[str], str], ...] = (
    (_word("google"), "Google"),
    (_word(r"openai|chatgpt|dall-e"), "OpenAI"),
    (_word("adobe"), "Adobe"),
    (_word("microsoft"), "Microsoft"),
    (_word("stability"), "Stability AI"),
    (_word(r"meta(?![\s._-]*data)"), "Meta"),
    (_word("bytedance"), "ByteDance"),
    (_word("amazon"), "Amazon"),
)

# C2PA Reader 설정 (c2pa-python 0.39 / SDK 0.92 기준 이름)
# 1. remote_manifest_fetch=false → 파일 밖(URL)에 있는 원격 매니페스트를 받으러 나가지 않음
# 2. ocsp_fetch=false → 인증서 폐기 여부(OCSP)를 확인하러 나가지 않음
# 3. allowed_network_hosts=[] → 허용 호스트를 비워서 혹시 남은 네트워크 요청도 막음
# 4. SDK 는 모르는 키 이름을 오류 없이 무시함 → 위 이름은 SDK 0.92 DLL 에서 확인한 값. c2pa-python 버전을 올리면 다시 확인할 것
_C2PA_OFFLINE_SETTINGS = {
    "verify": {"remote_manifest_fetch": False, "ocsp_fetch": False},
    "core": {"allowed_network_hosts": []},
}

# C2PA 읽기 결과 상태 (_read_c2pa 가 돌려줌)
# 1. none = 패키지 없음·설정 실패·매니페스트 없음·NotSupported(읽을 수 없는 형식)·C2PA 흔적(JUMBF)이 없는 파일의 기타 오류 → 건너뜀 (EXIF +1 허용)
# 2. present = 매니페스트를 읽음 → _judge_c2pa_store 로 판정
# 3. error = C2PA 흔적이 있는 파일의 기타 오류, 또는 Reader 가 빈·이상한 JSON 을 줌 → +1 을 막고 "C2PA 읽기 실패"
#    (PNG·WEBP 청크 과다로 Reader 를 건너뛴 경우도 _c2pa_step 에서 같은 문구로 처리)
# 4. remote = 매니페스트가 파일 밖(URL)에만 있다고 적혀 있음 → 네트워크를 열지 않으므로 확인 못 함 → +1 을 막고 "C2PA 원격 정보"
C2PA_NONE = "none"
C2PA_PRESENT = "present"
C2PA_ERROR = "error"
C2PA_REMOTE = "remote"

# 파일 형식 표시 바이트
# 1. PNG 시그니처 8바이트 / PNG 텍스트 청크 타입 3가지
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_TEXT_TYPES = (b"tEXt", b"zTXt", b"iTXt")


# Stage 1 결과 묶음 (orchestrator 가 Stage 4·5 로 넘김)
# 1. status_code·score_delta·detail 만 응답에 들어감 → metrics.meta_status_code 와 내역서 4번째 줄
# 2. 나머지(camera_*·software·has_c2pa·raw_tags·ai_tag_found)는 메모리에서만 쓰는 디버깅용 → 응답·DB 에 저장 안 됨
@dataclass
class MetadataResult:
    status_code: int = META_NEUTRAL
    score_delta: int = 0                       # breakdown 에 표시될 점수
    detail: str = DETAIL_NEUTRAL
    camera_make: str | None = None
    camera_model: str | None = None
    software: str | None = None
    has_c2pa: bool = False
    raw_tags: dict[str, str] = field(default_factory=dict)
    ai_tag_found: str | None = None            # 찾은 AI 도구 이름 (예: "Midjourney")


# C2PA 단계 결과 (_c2pa_step → _analyze)
# 1. code·detail·vendor = _judge_c2pa_store 결과 (C2PA 가 없으면 0·None·None)
# 2. blocks_camera = 서명 실패·읽기 실패·원격 정보 → EXIF 카메라 +1 을 막음
@dataclass
class _C2paOutcome:
    code: int = META_NEUTRAL
    detail: str | None = None
    vendor: str | None = None
    blocks_camera: bool = False


# PNG 청크 읽기 결과 (_read_png_chunks)
# 1. texts = 텍스트 청크(키 소문자 → 값, 64KB·XMP 256KB 에서 자름) / exif = eXIf 청크 바이트
# 2. comfy_keys = 자르기 전 원문에 "class_type" 이 있던 prompt·workflow 키 → 64KB 를 넘는 ComfyUI JSON 도 구조 판정
# 3. error = 깨진 청크·상한 초과로 읽지 못한 부분이 있음
@dataclass
class _PngChunks:
    texts: dict[str, str] = field(default_factory=dict)
    exif: bytes | None = None
    comfy_keys: set[str] = field(default_factory=set)
    error: bool = False


# 텍스트 메타데이터 묶음 (_collect_texts)
# 1. machine = 기계 칸 글들(-1 가능) / human = 사람 칸 글들(언급만) / png·comfy_keys = PNG 텍스트 원본과 ComfyUI 표시(구조 판정용)
# 2. xmp = XMP 원문(256KB 까지) / exif = PNG eXIf 바이트 / img = JPEG·WEBP 용 Pillow 이미지(헤더만 읽음)
# 3. raw = raw_tags 후보 / error = 읽다가 오류·상한 초과가 있었는지
@dataclass
class _TextMeta:
    machine: list[str] = field(default_factory=list)
    human: list[str] = field(default_factory=list)
    png: dict[str, str] = field(default_factory=dict)
    comfy_keys: set[str] = field(default_factory=set)
    xmp: str = ""
    exif: bytes | None = None
    img: Image.Image | None = None
    raw: dict[str, str] = field(default_factory=dict)
    error: bool = False


# EXIF 단계 결과 (_exif_step → _analyze)
# 1. ai_tool = 강한 키워드 또는 (카메라 정보 없는) 약한 키워드로 찾은 -1 도구 이름
# 2. weak_conflict = 카메라 정보가 있는데 Software 에 약한 키워드 → -1 도 +1 도 아닌 0 + "같은 단어" 문구
# 3. camera_detail·editing·mention·error = +1 문구 / 편집 흔적 / 사람 칸 언급 / 파싱 오류
@dataclass
class _ExifOutcome:
    ai_tool: str | None = None
    weak_conflict: bool = False
    camera_detail: str | None = None
    editing: bool = False
    mention: str | None = None
    error: bool = False


# 메타데이터 분석 (Stage 1 진입점)
# 1. 입력: raw_bytes(원본 파일), exif_bytes(Stage 0 에서 뽑은 EXIF, 없으면 None), mime
# 2. 확인 순서: C2PA → PNG 텍스트·XMP → EXIF → 아무것도 없으면 중립 → EXIF 가 없는 SD·ComfyUI PNG, C2PA 만 있는 ChatGPT 이미지도 잡음
# 3. -1 과 +1 이 동시에 해당하면 -1 우선 → AI 표시가 있으면 카메라 정보가 있어도 AI 로 봄
# 4. 예상 못 한 오류도 전부 중립 + 오류 문구로 바꿈 → 서버가 500 을 내지 않음
def analyze_metadata(raw_bytes: bytes, exif_bytes: bytes | None, mime: str) -> MetadataResult:
    try:
        return _analyze(raw_bytes, exif_bytes, mime)
    except Exception:
        return _finish(MetadataResult(), META_NEUTRAL, DETAIL_PARSE_ERROR)


# 실제 분석 흐름 (단계별 함수를 차례로 부름)
# 1. 각 단계가 -1 을 찾으면 바로 끝냄 → -1 우선 규칙
# 2. +1 은 C2PA 카메라 서명 → EXIF 카메라 정보 순. C2PA 서명 실패·읽기 실패·원격 정보, Software 약한 키워드 충돌이면 +1 을 주지 않음
#    EXIF 카메라 정보 +1 은 Software 에 편집 프로그램 흔적이 없을 때만 → 있으면 중립 + "카메라 정보는 있지만 가점하지 않음" 문구
#    EXIF 카메라 정보 +1 은 삼성 SEF 편집 흔적(PhotoEditor_Re_Edit_Data)이 없을 때만 → 있으면 중립 + 삼성 편집 문구
#    EXIF 카메라 정보 +1 은 Credit 칸에 AI 편집 문구(애플·구글)가 없을 때만 → 있으면 중립 + Credit 문구 (IPTC DST 가 있으면 이미 위에서 -1)
#    (C2PA 카메라 서명 +1 은 편집 흔적과 상관없이 그대로)
# 3. 사람 칸(설명·코멘트·XMP 본문)의 AI 도구 이름은 -1 근거로 쓰지 않음 → 결과가 0 이고 언급 문구가 뽑힐 때만 ai_tag_found 에 남김
# 4. 0 의 문구는 _neutral_detail 이 우선순위대로 고름
def _analyze(raw_bytes: bytes, exif_bytes: bytes | None, mime: str) -> MetadataResult:
    result = MetadataResult()

    c2pa = _c2pa_step(raw_bytes, mime, result)
    if c2pa.code == META_AI_SIGNATURE and c2pa.detail:
        result.ai_tag_found = c2pa.vendor
        return _finish(result, META_AI_SIGNATURE, c2pa.detail)

    meta = _collect_texts(raw_bytes)
    for key, value in meta.raw.items():
        _put_raw(result.raw_tags, key, value)
    iptc_name, iptc_detail = _xmp_ai_source(meta.xmp)  # IPTC 표준 표시는 키워드보다 우선
    if iptc_name and iptc_detail:
        result.ai_tag_found = iptc_name
        return _finish(result, META_AI_SIGNATURE, iptc_detail)
    tool = _find_ai_in_texts(meta)
    if tool:
        result.ai_tag_found = tool
        return _finish(result, META_AI_SIGNATURE, f"AI 생성 도구 흔적 발견 ({tool})")

    exif = _exif_step(exif_bytes or meta.exif, meta.img, result)
    if exif.ai_tool:
        result.ai_tag_found = exif.ai_tool
        return _finish(result, META_AI_SIGNATURE, f"AI 생성 도구 흔적 발견 ({exif.ai_tool})")

    # -1 이면 계산 전에 끝나 표시 없음, C2PA 카메라 +1 이어도 표시 (디버깅용, 응답·DB 로 안 나감)
    samsung_edit = _has_samsung_edit(raw_bytes)
    if samsung_edit:
        _put_raw(result.raw_tags, "samsung:edit", "(있음)")
    credit_ai_edit, has_credit = _credit_ai_edit(meta.xmp, meta.img)
    if credit_ai_edit:
        _put_raw(result.raw_tags, "credit", credit_ai_edit)
    elif has_credit:
        _put_raw(result.raw_tags, "credit", "(있음)")  # 정해진 문구가 아니면 원문은 넣지 않음 (사진가 이름 등 사람이 쓴 글)

    if not (c2pa.blocks_camera or exif.weak_conflict):
        if c2pa.code == META_CAMERA and c2pa.detail:
            return _finish(result, META_CAMERA, c2pa.detail)
        if exif.camera_detail and not exif.editing and not samsung_edit and not credit_ai_edit:
            return _finish(result, META_CAMERA, exif.camera_detail)

    # 아무것도 해당 없으면 중립 (이 분기는 지우지 말 것: EXIF 없음 = 감점 금지)
    mention = _first_match(meta.human) or exif.mention
    detail = _neutral_detail(c2pa, exif, meta.error or exif.error, mention, samsung_edit, bool(credit_ai_edit))
    if detail == DETAIL_MENTION:
        result.ai_tag_found = mention
    return _finish(result, META_NEUTRAL, detail)


# 0 일 때 detail 고르기 (위에서부터 먼저 해당하는 것)
# 1. C2PA 서명 실패·읽기 실패·원격 정보 → 2. Software 약한 키워드 충돌 → 3. 파싱 오류 → 4. 편집 흔적(Software 편집 → 삼성 SEF 편집 → Credit AI 편집)
#    → 5. 사람 칸 AI 도구 언급 → 6. "C2PA 정보 있음" → 7. 기존 중립 문구
# 2. 4번 편집 흔적은 카메라 촬영 정보도 있으면 DETAIL_EDITING_CAMERA·DETAIL_CREDIT_AI_EDIT_CAMERA → +1 이 빠진 이유가 내역서에 보임
#    Software 편집과 삼성 SEF 편집이 겹치면 Software 편집 문구가 먼저 → 점수는 같은 0
#    Credit 은 사람 칸·실제 기기 표본 없음이라 편집 흔적 중 마지막, 언급보다는 앞 (+1 을 막는 이유라서 보여야 함)
# 3. 파싱 오류가 겹치면(예: 카메라 EXIF + 편집 Software 인데 PNG 청크가 깨짐) 파싱 오류 문구가 먼저 → 점수는 같은 0
def _neutral_detail(c2pa: _C2paOutcome, exif: _ExifOutcome, parse_error: bool, mention: str | None,
                    samsung_edit: bool, credit_ai_edit: bool) -> str:
    if c2pa.blocks_camera and c2pa.detail:
        return c2pa.detail
    if exif.weak_conflict:
        return DETAIL_WEAK_CONFLICT
    if parse_error:
        return DETAIL_PARSE_ERROR
    if exif.editing:
        return DETAIL_EDITING_CAMERA if exif.camera_detail else DETAIL_EDITING
    if samsung_edit:
        return DETAIL_SAMSUNG_EDIT
    if credit_ai_edit:
        return DETAIL_CREDIT_AI_EDIT_CAMERA if exif.camera_detail else DETAIL_CREDIT_AI_EDIT
    if mention:
        return DETAIL_MENTION
    if c2pa.detail == DETAIL_C2PA_PRESENT:
        return DETAIL_C2PA_PRESENT
    return DETAIL_NEUTRAL


# 결과 마무리
# 1. status_code 에 맞는 점수를 상수표에서 가져옴 → 점수 기준이 SCORE_DELTA 한 곳에만 있음
def _finish(result: MetadataResult, code: int, detail: str) -> MetadataResult:
    result.status_code = code
    result.score_delta = SCORE_DELTA[code]
    result.detail = detail
    return result


# ── C2PA ─────────────────────────────────────────────────

# C2PA 단계 → _C2paOutcome (result 의 has_c2pa·raw_tags["c2pa"] 도 채움)
# 1. PNG·WEBP 청크가 1만 개를 넘으면 Reader 를 부르지 않고 "읽기 실패" → C2PA 가 있는지 모르므로 has_c2pa=False
# 2. error·remote → +1 차단 / present → _judge_c2pa_store 로 판정 (서명 실패·판정 중 예외도 +1 차단)
def _c2pa_step(raw_bytes: bytes, mime: str, result: MetadataResult) -> _C2paOutcome:
    if _too_many_chunks(raw_bytes):
        result.raw_tags["c2pa"] = "건너뜀 (청크 과다)"
        return _C2paOutcome(detail=DETAIL_C2PA_READ_ERROR, blocks_camera=True)

    state, store = _read_c2pa(raw_bytes, mime)
    if state == C2PA_ERROR:
        result.has_c2pa = True
        result.raw_tags["c2pa"] = "읽기 실패"
        return _C2paOutcome(detail=DETAIL_C2PA_READ_ERROR, blocks_camera=True)
    if state == C2PA_REMOTE:
        result.has_c2pa = True
        result.raw_tags["c2pa"] = "원격 (확인 안 함)"
        return _C2paOutcome(detail=DETAIL_C2PA_REMOTE, blocks_camera=True)
    if state != C2PA_PRESENT or store is None:
        return _C2paOutcome()

    result.has_c2pa = True
    code, detail, vendor = _judge_c2pa_store(store)
    result.raw_tags["c2pa"] = "읽기 실패" if detail == DETAIL_C2PA_READ_ERROR else "있음"
    blocks = detail in (DETAIL_C2PA_INVALID, DETAIL_C2PA_READ_ERROR)
    return _C2paOutcome(code=code, detail=detail, vendor=vendor, blocks_camera=blocks)


# C2PA 매니페스트 읽기 → (상태, store)
# 1. c2pa 패키지는 함수 안에서 import → 패키지가 없는 PC 에서도 서버가 켜지고 C2PA 확인만 건너뜀 (none)
# 2. 네트워크를 끈 설정(_C2PA_OFFLINE_SETTINGS)으로만 읽음 → 설정 적용이 실패하면 아예 읽지 않음 (none)
# 3. 오류 분류: 원격 매니페스트 → remote / NotSupported → none / 그 밖 → C2PA 흔적이 있으면 error, 없으면 none
# 4. Reader 가 빈·이상한 JSON 을 주면 error → 변조된 서명을 "없음" 으로 넘기지 않음
def _read_c2pa(raw_bytes: bytes, mime: str) -> tuple[str, dict | None]:
    try:
        import c2pa  # type: ignore[import-not-found]
    except ImportError:
        return C2PA_NONE, None
    try:
        context = c2pa.Context.from_dict(_C2PA_OFFLINE_SETTINGS)
    except Exception:
        return C2PA_NONE, None
    try:
        reader = c2pa.Reader.try_create(mime, io.BytesIO(raw_bytes), None, context)
        if reader is None:
            return C2PA_NONE, None
        try:
            store = json.loads(reader.json())
        finally:
            reader.close()
        if isinstance(store, dict) and store:
            return C2PA_PRESENT, store
        return C2PA_ERROR, None
    except Exception as exc:
        if _is_remote_manifest_error(exc, c2pa):
            return C2PA_REMOTE, None
        if type(exc).__name__.endswith("NotSupported"):
            return C2PA_NONE, None
        return (C2PA_ERROR if _has_c2pa_marker(raw_bytes) else C2PA_NONE), None
    finally:
        try:
            context.close()
        except Exception:
            pass


# Reader 오류가 "원격 매니페스트를 받아야 함" 인지 확인
# 1. 먼저 클래스: c2pa.C2paError.RemoteManifest(실제 이름 _C2paRemoteManifest) 이거나 이름에 RemoteManifest 가 있으면 원격
# 2. 보조로 메시지: 0.39 는 기본 C2paError("Remote: must fetch remote manifests from url ...")를 냄
#    → "remote:" 로 시작하거나 "must fetch remote manifest" 가 있을 때만 원격 (받으러 갔다 실패한 다른 오류 문구와 섞이지 않게)
def _is_remote_manifest_error(exc: Exception, c2pa_module: Any) -> bool:
    remote_cls = getattr(getattr(c2pa_module, "C2paError", None), "RemoteManifest", None)
    if isinstance(remote_cls, type) and isinstance(exc, remote_cls):
        return True
    if "RemoteManifest" in type(exc).__name__:
        return True
    message = str(exc)[:500].lower()
    return message.startswith("remote:") or "must fetch remote manifest" in message


# PNG·WEBP 청크가 너무 많은지 (C2PA Reader 를 부르기 전 확인)
# 1. 청크 머리(길이·타입)만 따라가며 개수를 셈 → 1만 개를 넘으면 True (내용은 읽지 않아 빠름)
# 2. JPEG 등 다른 형식은 항상 False
def _too_many_chunks(raw: bytes) -> bool:
    if raw.startswith(_PNG_SIGNATURE):
        count = sum(1 for ctype, _, _ in _png_chunks(raw, MAX_C2PA_CONTAINER_CHUNKS + 1) if ctype)
        return count > MAX_C2PA_CONTAINER_CHUNKS
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        pos = 12
        for _ in range(MAX_C2PA_CONTAINER_CHUNKS + 1):
            if pos + 8 > len(raw):
                return False
            (size,) = struct.unpack("<I", raw[pos + 4:pos + 8])  # WEBP 청크 = 타입(4) 길이(4) 데이터(+홀수면 1바이트)
            pos += 8 + size + (size & 1)
        return True
    return False


# 파일 안에 C2PA 데이터 흔적이 있는지
# 1. C2PA 매니페스트는 JUMBF 상자("jumb")와 "c2pa" 라벨로 저장됨 → 둘 다 있으면 C2PA 가 들어 있는 파일로 봄
# 2. 바이트 검색만 함 → 원본은 바뀌지 않음
def _has_c2pa_marker(raw_bytes: bytes) -> bool:
    return b"jumb" in raw_bytes and b"c2pa" in raw_bytes


# C2PA 판정 (테스트에서 dict 로 바로 검사하는 짧은 형태)
# 1. _judge_c2pa_store 결과에서 회사 이름만 뺀 (status_code, detail) 반환
def _judge_c2pa(manifest: dict) -> tuple[int, str]:
    code, detail, _ = _judge_c2pa_store(manifest)
    return code, detail


# C2PA 판정 본체 → (status_code, detail, AI 회사 이름 또는 None)
# 1. active 매니페스트부터 ingredient 체인을 BFS 로 거슬러 올라가며 AI 표시를 찾음 → 어디든 있으면 -1 (신뢰·서명 상태와 무관)
#    Gemini 처럼 마지막 단계는 "composite" 이고 AI 표시는 이전 단계에만 있는 경우도 잡음
# 2. trainedAlgorithmicMedia 가 하나라도 있으면 "AI 생성", compositeWithTrainedAlgorithmicMedia 만 있으면 "AI 합성·편집" 문구
# 3. active 매니페스트가 digitalCapture 이고 "서명 실패"가 아니면 → +1 (신뢰 목록 미확인이면 detail 에 표시)
# 4. digitalCapture 인데 "서명 실패" → 0 + "C2PA 서명 검증 실패" / 그 외 → 0 + "C2PA 정보 있음"
# 5. 판정 중 예외 → 0 + "C2PA 읽기 실패" → _c2pa_step 에서 +1 을 막음
def _judge_c2pa_store(store: dict) -> tuple[int, str, str | None]:
    try:
        sources: set[str] = set()
        vendor: str | None = None
        for m in _manifest_chain(store):
            found = _digital_source_types(m) & _AI_SOURCES
            if found and vendor is None:
                vendor = _vendor_name(m)
            sources |= found
        if sources:
            detail = DETAIL_C2PA_AI if _SRC_AI in sources else DETAIL_C2PA_AI_COMPOSITE
            return META_AI_SIGNATURE, f"{detail} ({vendor})", vendor

        failed, has_trust_codes = _c2pa_validation(store)
        if _C2PA_CAPTURE_SOURCE in _digital_source_types(_active_manifest(store)):
            if failed:
                return META_NEUTRAL, DETAIL_C2PA_INVALID, None
            return META_CAMERA, DETAIL_C2PA_CAMERA_UNTRUSTED if has_trust_codes else DETAIL_C2PA_CAMERA, None
        if failed:
            return META_NEUTRAL, DETAIL_C2PA_INVALID, None
        return META_NEUTRAL, DETAIL_C2PA_PRESENT, None
    except Exception:
        return META_NEUTRAL, DETAIL_C2PA_READ_ERROR, None


# 활성 매니페스트 꺼내기
# 1. Reader.json() 형식(active_manifest + manifests)이면 활성 것을 고름
# 2. 아니면 넘어온 dict 자체를 매니페스트로 봄 → 테스트에서 단일 매니페스트도 넣을 수 있음
def _active_manifest(store: dict) -> dict:
    label = store.get("active_manifest")
    manifests = store.get("manifests")
    if isinstance(label, str) and isinstance(manifests, dict) and isinstance(manifests.get(label), dict):
        return manifests[label]
    return store


# active 매니페스트 → ingredient 체인 순서대로 매니페스트 꺼내기
# 1. 너비 우선(BFS) → 각 매니페스트를 가장 짧은 경로로 처음 방문 → 긴 경로로 먼저 닿아 깊이 제한에 걸리는 일이 없음
# 2. ingredients[].relationship 이 parentOf·componentOf 인 것만, active_manifest 라벨로 store["manifests"] 에서 찾음 → 없는 라벨이면 그 가지만 멈춤
# 3. 방문 기록(라벨) + 최대 깊이 16 → 순환 구조나 너무 긴 체인에서도 반드시 끝남
def _manifest_chain(store: dict) -> list[dict]:
    manifests = store.get("manifests")
    manifests = manifests if isinstance(manifests, dict) else {}
    start_label = store.get("active_manifest") if isinstance(store.get("active_manifest"), str) else None

    chain: list[dict] = []
    seen: set[str | None] = {start_label}
    queue: deque[tuple[dict, int]] = deque([(_active_manifest(store), 0)])
    while queue:
        current, depth = queue.popleft()
        chain.append(current)
        if depth >= _C2PA_MAX_DEPTH:
            continue
        ingredients = current.get("ingredients")
        for ing in ingredients if isinstance(ingredients, list) else []:
            if not isinstance(ing, dict):
                continue
            if str(ing.get("relationship", "")).lower() not in _C2PA_FOLLOW_RELATIONSHIPS:
                continue
            label = ing.get("active_manifest")
            if not isinstance(label, str) or label in seen or not isinstance(manifests.get(label), dict):
                continue
            seen.add(label)
            queue.append((manifests[label], depth + 1))
    return chain


# c2pa.actions(v1·v2) 안의 digitalSourceType 모으기
# 1. 라벨의 "__N" 접미사(같은 라벨이 여러 개일 때 SDK 가 붙임)를 떼고 비교 → "c2pa.actions.v2__1" 도 읽음
# 2. IPTC URL 의 마지막 부분만 소문자로 → URL 앞부분이 달라도 같은 값으로 비교
def _digital_source_types(manifest: dict) -> set[str]:
    found: set[str] = set()
    assertions = manifest.get("assertions")
    for assertion in assertions if isinstance(assertions, list) else []:
        if not isinstance(assertion, dict) or not isinstance(assertion.get("label"), str):
            continue
        if assertion["label"].split("__", 1)[0] not in _C2PA_ACTION_LABELS:
            continue
        data = assertion.get("data")
        actions = data.get("actions") if isinstance(data, dict) else None
        for action in actions if isinstance(actions, list) else []:
            if isinstance(action, dict) and isinstance(action.get("digitalSourceType"), str):
                found.add(_last_segment(action["digitalSourceType"]).lower())
    return found


# AI 표시가 나온 매니페스트의 회사 이름 (ai_tag_found·detail 용)
# 1. claim_generator_info[].name → 없으면 claim_generator 에서 _C2PA_VENDORS 표의 이름을 찾음
# 2. 못 찾으면 "C2PA"
def _vendor_name(manifest: dict) -> str:
    names: list[str] = []
    info = manifest.get("claim_generator_info")
    if isinstance(info, list):
        names += [str(i["name"]) for i in info if isinstance(i, dict) and i.get("name")]
    elif isinstance(info, dict) and info.get("name"):
        names.append(str(info["name"]))
    if not names and isinstance(manifest.get("claim_generator"), str):
        names.append(manifest["claim_generator"])
    for name in names:
        lower = name[:NAME_MAX_LEN].lower()
        for pattern, vendor in _C2PA_VENDORS:
            if pattern.search(lower):
                return vendor
    return "C2PA"


# 서명 상태 판단
# 1. validation_status 와 validation_results.activeManifest.failure 의 코드를 모두 봄
# 2. 신뢰 관련 코드(untrusted·ocsp.skipped)는 실패로 세지 않음 → 신뢰 목록이 없어서 생기는 정상 상황
# 3. validation_state == "Invalid" 이거나 그 밖의 실패 코드가 있으면 "서명 실패"
# 4. 반환: (서명 실패인지, 신뢰 관련 코드가 있었는지)
def _c2pa_validation(store: dict) -> tuple[bool, bool]:
    entries: list[Any] = []
    for obj in (store, _active_manifest(store)):
        status = obj.get("validation_status")
        if isinstance(status, list):
            entries += status
        results = obj.get("validation_results")
        active = results.get("activeManifest") if isinstance(results, dict) else None
        failure = active.get("failure") if isinstance(active, dict) else None
        if isinstance(failure, list):
            entries += failure

    failed = False
    has_trust_codes = False
    for e in entries:
        code = str(e.get("code", "") if isinstance(e, dict) else e).lower()
        if code in _C2PA_TRUST_CODES or code.endswith(_C2PA_TRUST_SUFFIXES):
            has_trust_codes = True
        elif code:
            failed = True

    state = store.get("validation_state")
    if isinstance(state, str) and state.lower() == "invalid":
        failed = True
    return failed, has_trust_codes


# ── PNG 텍스트·XMP ───────────────────────────────────────

# 텍스트 메타데이터 모으기 → _TextMeta
# 1. PNG: 청크를 직접 순회(_read_png_chunks) → 픽셀·APNG 프레임은 디코딩하지 않고, 이미지 데이터 뒤 텍스트 청크까지 읽음
# 2. JPEG·WEBP: Pillow 헤더 정보(img.info)의 xmp·comment(JPEG COM 마커)만 씀 → 같은 XMP 가 두 키에 있으면 한 번만
# 3. 사람 칸: PNG 기계 키 밖의 텍스트, JPEG 코멘트, XMP 본문(dc:subject·description 포함) / 기계 칸: PNG 기계 키, XMP CreatorTool
def _collect_texts(raw_bytes: bytes) -> _TextMeta:
    meta = _TextMeta()
    if raw_bytes.startswith(_PNG_SIGNATURE):
        png = _read_png_chunks(raw_bytes)
        meta.error = png.error
        meta.xmp = png.texts.pop(_XMP_PNG_KEY, "")
        meta.png, meta.comfy_keys, meta.exif = png.texts, png.comfy_keys, png.exif
        meta.machine += [v for k, v in png.texts.items() if k in _PNG_MACHINE_KEYS]
        meta.human += [v for k, v in png.texts.items() if k not in _PNG_MACHINE_KEYS]
        if "software" in png.texts:
            meta.raw["png:software"] = png.texts["software"]
    else:
        try:
            meta.img = Image.open(io.BytesIO(raw_bytes))
            info = dict(meta.img.info)
        except Exception:
            meta.error = True
            return meta
        xmps: list[str] = []
        for key in _XMP_INFO_KEYS:
            value = info.get(key)
            if isinstance(value, (str, bytes)) and _to_text(value) not in xmps:
                xmps.append(_to_text(value))
        meta.xmp = "\n".join(xmps)[:MAX_XMP_CHARS]
        comment = info.get("comment")
        if isinstance(comment, (str, bytes)) and comment:
            meta.human.append(_to_text(comment))
            meta.raw["jpeg:comment"] = "(있음)"  # 원문은 사람이 쓴 글이라 넣지 않음

    if meta.xmp:
        tool = _xmp_creator_tool(meta.xmp)
        if tool:
            meta.machine.append(tool)
            meta.raw["xmp:CreatorTool"] = tool
        meta.human.append(meta.xmp)
    return meta


# PNG 청크 머리 따라가기 (공통 순회기)
# 1. (타입, 데이터 시작, 데이터 끝) 을 차례로 내보냄 → IEND 를 내보낸 뒤 멈춤 (데이터·CRC 는 읽지 않아 빠름)
# 2. 길이가 파일보다 크거나 max_chunks 개를 다 돌면 (b"", -1, -1) 을 마지막으로 내보냄 → 받는 쪽이 "끝까지 못 읽음" 으로 처리
def _png_chunks(raw: bytes, max_chunks: int) -> Iterator[tuple[bytes, int, int]]:
    pos = len(_PNG_SIGNATURE)
    for _ in range(max_chunks):
        if pos + 8 > len(raw):
            break
        length, ctype = struct.unpack(">I4s", raw[pos:pos + 8])  # PNG 청크 = 길이(4) 타입(4) 데이터 CRC(4)
        start, end = pos + 8, pos + 8 + length
        if end + 4 > len(raw):
            break
        yield ctype, start, end
        if ctype == b"IEND":
            return
        pos = end + 4
    yield b"", -1, -1


# PNG 청크 읽기 → _PngChunks
# 1. tEXt(latin-1) / zTXt(압축) / iTXt(utf-8, 압축 가능) 와 eXIf 만 꺼냄 → IDAT·fdAT(이미지·APNG 프레임)는 건너뜀
# 2. 텍스트 청크 64개를 넘거나 합계가 4MB 를 넘은 뒤의 텍스트, 1MB 를 넘게 풀리는 압축 텍스트는 읽지 않고 오류 표시
# 3. 깨진 청크·20만 개 순회 상한 → 오류 표시 / prompt·workflow 원문의 "class_type" 은 자르기 전에 확인
def _read_png_chunks(raw: bytes) -> _PngChunks:
    out = _PngChunks()
    total = 0
    text_chunks = 0
    for ctype, start, end in _png_chunks(raw, MAX_PNG_CHUNKS):
        if not ctype:
            out.error = True
        elif ctype in _PNG_TEXT_TYPES:
            if text_chunks >= MAX_PNG_TEXT_CHUNKS or total >= MAX_PNG_TEXT_TOTAL:
                out.error = True
                continue
            text_chunks += 1
            parsed = _parse_png_text(ctype, raw[start:end])
            if parsed is _TOO_BIG:
                out.error = True
            elif parsed:
                key, value = parsed
                total += len(value)
                if key in _COMFY_KEYS and '"class_type"' in value:
                    out.comfy_keys.add(key)
                if key not in out.texts:
                    out.texts[key] = value[:MAX_XMP_CHARS if key == _XMP_PNG_KEY else MAX_TEXT_CHARS]
        elif ctype == b"eXIf" and out.exif is None:
            out.exif = raw[start:end]
    return out


# 압축 해제 상한을 넘은 PNG 텍스트 청크 표시
# 1. _parse_png_text 가 None(형식이 깨진 청크)과 구분해서 돌려줌 → 이 경우만 파싱 오류로 표시
_TOO_BIG: Any = object()


# PNG 텍스트 청크 하나 풀기 → (키 소문자, 값) / None(깨진 청크) / _TOO_BIG(압축 해제 상한 초과)
# 1. tEXt: 키\0값 / zTXt: 키\0방식\0압축값 / iTXt: 키\0압축여부 방식 언어\0번역키\0값
# 2. 1MB 를 넘게 풀리면 _TOO_BIG → 그 청크는 버리고 파싱 오류로 표시
def _parse_png_text(ctype: bytes, data: bytes) -> Any:
    try:
        key_raw, sep, rest = data.partition(b"\x00")
        if not sep or not key_raw:
            return None
        key = key_raw.decode("latin-1").lower()
        if ctype == b"tEXt":
            return key, rest.decode("latin-1")
        if ctype == b"zTXt":
            body = _inflate_limited(rest[1:])
            return (key, body.decode("latin-1")) if body is not None else _TOO_BIG
        compressed, rest = rest[:1] == b"\x01", rest[2:]
        _lang, _, rest = rest.partition(b"\x00")
        _translated, _, body = rest.partition(b"\x00")
        if compressed:
            body = _inflate_limited(body)
            if body is None:
                return _TOO_BIG
        return key, body.decode("utf-8", errors="ignore")
    except Exception:
        return None


# zlib 압축 해제 (출력 상한 있음)
# 1. decompressobj 로 최대 1MB+1 까지만 풂 → 그보다 크게 풀리는 압축폭탄이면 None (메모리·CPU 보호)
def _inflate_limited(data: bytes) -> bytes | None:
    d = zlib.decompressobj()
    out = d.decompress(data, MAX_PNG_INFLATE + 1)
    if len(out) > MAX_PNG_INFLATE or d.unconsumed_tail:
        return None
    return out


# XMP 의 IPTC DigitalSourceType 이 AI 생성인지 확인 → (값 이름, detail) 또는 (None, None)
# 1. _XMP_DST_RE 로 태그·속성 자리의 값을 모두 꺼내 URL 마지막 부분을 소문자로 비교
# 2. trainedAlgorithmicMedia 가 있으면 "AI 생성", compositeWithTrainedAlgorithmicMedia 만 있으면 "AI 합성·편집"
# 3. digitalCapture 등 다른 값은 무시 → XMP 는 위조가 쉬워서 +1 근거로 쓰지 않음
def _xmp_ai_source(xmp: str) -> tuple[str | None, str | None]:
    if not xmp:
        return None, None
    found: dict[str, str] = {}
    for match in _XMP_DST_RE.finditer(xmp):
        name = _last_segment(next((g for g in match.groups() if g), ""))
        if name.lower() in _AI_SOURCES:
            found.setdefault(name.lower(), name)
    if _SRC_AI in found:
        return found[_SRC_AI], DETAIL_IPTC_AI
    if _SRC_AI_COMPOSITE in found:
        return found[_SRC_AI_COMPOSITE], DETAIL_IPTC_AI_COMPOSITE
    return None, None


# XMP 의 xmp:CreatorTool(만든 프로그램 이름) 꺼내기
# 1. 태그·속성 자리의 처음 나온 값만, 200자까지 → 기계 칸으로 써서 약한 키워드(Firefly 등)도 확인
def _xmp_creator_tool(xmp: str) -> str | None:
    match = _XMP_CREATOR_TOOL_RE.search(xmp)
    if not match:
        return None
    value = next((g for g in match.groups() if g), "").strip()
    return value[:NAME_MAX_LEN] or None


# Credit 칸에 AI 편집 문구가 있는지 → (맞은 문구 또는 None, Credit 칸이 하나라도 있었는지)
# 1. XMP: _XMP_CREDIT_RE 로 태그·속성 자리의 값을 모두 꺼냄 (XMP 는 이미 256KB 에서 잘림 → 정규식 시간이 묶임)
# 2. IPTC IIM 2:110: JPEG(MPO 포함)만 Pillow getiptcinfo 로 읽음 (APP13 Photoshop 0x0404) → WEBP·PNG 는 IIM 이 없어 XMP 만
#    값은 bytes 또는 list[bytes] → utf-8(깨진 글자 버림), 200자에서 자름
#    읽다가 예외가 나면 Credit 없음으로 봄 → 파싱 오류로 세지 않아 이상한 IPTC 가 든 기존 사진의 +1·문구가 바뀌지 않음
# 3. 앞뒤 공백 제거·소문자 후 _CREDIT_AI_EDIT_VALUES 와 정확히 같을 때만 → 부분 일치 없음
def _credit_ai_edit(xmp: str, img: Image.Image | None) -> tuple[str | None, bool]:
    values: list[str] = []
    if xmp:
        for match in _XMP_CREDIT_RE.finditer(xmp):
            values.append(next((g for g in match.groups() if g), ""))
    if isinstance(img, JpegImagePlugin.JpegImageFile):
        try:
            iptc = IptcImagePlugin.getiptcinfo(img) or {}
            raw = iptc.get(_IIM_CREDIT)
            for item in raw if isinstance(raw, list) else [raw]:
                if isinstance(item, (bytes, bytearray)):
                    values.append(_to_text(item[:NAME_MAX_LEN * 4])[:NAME_MAX_LEN])  # utf-8 한 글자 최대 4바이트
        except Exception:
            pass
    for value in values:
        cleaned = value.strip()
        if cleaned.lower() in _CREDIT_AI_EDIT_VALUES:
            return cleaned, True
    return None, bool(values)


# 기계 칸에서 AI 도구 찾기 (-1 근거)
# 1. 기계 칸(PNG parameters·prompt·workflow·software, XMP CreatorTool)은 강한+약한 키워드
# 2. 키워드가 없어도 구조로 판단 → A1111 parameters("Steps:"+"Sampler:") = Stable Diffusion,
#    prompt/workflow 원문에 "class_type" 이 있거나 ComfyUI JSON 이면 = ComfyUI
# 3. 사람 칸은 여기서 보지 않음 → 실사 설명·캡션 때문에 -1 이 나오지 않음
def _find_ai_in_texts(meta: _TextMeta) -> str | None:
    for text in meta.machine:
        tool = _match_ai(text, allow_weak=True)
        if tool:
            return tool
    params = meta.png.get("parameters", "")
    if "Steps:" in params and "Sampler:" in params:
        return "Stable Diffusion"
    for key in _COMFY_KEYS:
        if key in meta.comfy_keys or (key in meta.png and _looks_like_comfyui(meta.png[key])):
            return "ComfyUI"
    return None


# ComfyUI JSON 인지 확인
# 1. JSON 으로 읽히고 안쪽 어딘가에 "class_type"(prompt) 또는 nodes[].type(workflow) 가 있으면 ComfyUI
def _looks_like_comfyui(text: str) -> bool:
    try:
        data = json.loads(text)
    except Exception:
        return False
    if isinstance(data, dict):
        if any(isinstance(v, dict) and "class_type" in v for v in data.values()):
            return True
        nodes = data.get("nodes")
        if isinstance(nodes, list) and any(isinstance(n, dict) and "type" in n for n in nodes):
            return True
    return False


# ── EXIF ────────────────────────────────────────────────

# EXIF 단계 → _ExifOutcome (result 의 camera_*·software·raw_tags 도 채움)
# 1. Software(기계 칸): 강한 키워드 → -1 / 약한 키워드 → 카메라 정보가 없으면 -1, 있으면 0 + "같은 단어" (신호 충돌이라 중립)
# 2. ImageDescription·UserComment(사람 칸): 강한 키워드는 "언급" 후보로만
# 3. Make·Model + 노출 정보(ExposureTime 또는 ISO) → +1 후보 / 편집 프로그램 → 편집 흔적 (둘 다면 _analyze 가 +1 을 주지 않음)
def _exif_step(exif_bytes: bytes | None, img: Image.Image | None, result: MetadataResult) -> _ExifOutcome:
    exif, error = _load_exif(exif_bytes, img)
    out = _ExifOutcome(error=error)
    if exif is None:
        return out
    info = _read_exif_fields(exif, result.raw_tags)
    result.camera_make, result.camera_model, result.software = info["make"], info["model"], info["software"]
    has_camera = bool(info["make"] and info["model"] and info["has_exposure"])

    strong = _match_ai(info["software"])
    weak = None if strong else _match_weak(info["software"])
    if strong or (weak and not has_camera):
        out.ai_tool = strong or weak
        return out
    out.weak_conflict = weak is not None
    out.mention = _first_match([info["description"], info["user_comment"]])
    if has_camera:
        out.camera_detail = f"카메라 촬영 정보 확인 ({_camera_name(info['make'], info['model'])})"
    out.editing = _is_editing(info["software"])
    return out


# EXIF 읽기
# 1. Stage 0 의 exif_bytes 또는 PNG eXIf 청크가 있으면 그걸 씀 → PNG 는 Pillow getexif() 를 부르지 않아 픽셀 디코딩이 없음
# 2. 둘 다 없으면 JPEG·WEBP 만 img.getexif() (헤더에서 읽음)
# 3. 반환: (Exif 또는 None, 읽다가 오류가 났는지)
def _load_exif(exif_bytes: bytes | None, img: Image.Image | None) -> tuple[Image.Exif | None, bool]:
    try:
        if exif_bytes:
            exif = Image.Exif()
            exif.load(exif_bytes)
        elif img is not None:
            exif = img.getexif()
        else:
            return None, False
    except Exception:
        return None, True
    return (exif if len(exif) > 0 else None), False


# EXIF 에서 필요한 값 꺼내기 + raw_tags 채우기
# 1. IFD0: Make·Model·Software·ImageDescription / Exif IFD(0x8769): ExposureTime·ISO·UserComment
# 2. raw_tags 에는 allowlist(_RAW_IFD0_TAGS·_RAW_EXIF_TAGS) 태그만 → GPS·일련번호·작성자 같은 개인정보는 들어가지 않음
def _read_exif_fields(exif: Image.Exif, raw_tags: dict[str, str]) -> dict[str, Any]:
    # EXIF 값 → 앞뒤 공백·NUL 을 뺀 글자
    # 1. 빈 글자는 None → Make/Model 이 비어 있으면 카메라 정보 없음으로 봄
    def text_of(value: Any) -> str | None:
        if value is None:
            return None
        s = _to_text(value).strip().strip("\x00").strip()
        return s or None

    try:
        sub = dict(exif.get_ifd(_TAG_EXIF_IFD))
    except Exception:
        sub = {}

    for tags, allow in ((exif, _RAW_IFD0_TAGS), (sub, _RAW_EXIF_TAGS)):
        for tag, name in allow.items():
            value = tags.get(tag)
            if value is not None and not isinstance(value, (bytes, bytearray)):
                _put_raw(raw_tags, f"exif:{name}", value)

    return {
        "make": text_of(exif.get(_TAG_MAKE)),
        "model": text_of(exif.get(_TAG_MODEL)),
        "software": text_of(exif.get(_TAG_SOFTWARE)),
        "description": text_of(exif.get(_TAG_IMAGE_DESCRIPTION)),
        "user_comment": _decode_user_comment(sub.get(_TAG_USER_COMMENT)),
        "has_exposure": sub.get(_TAG_EXPOSURE_TIME) is not None or sub.get(_TAG_ISO) is not None,
    }


# UserComment 디코딩
# 1. 앞 8바이트가 문자 코드: UNICODE → utf-16, ASCII·빈 코드·JIS → utf-8 로 읽음 (JIS 전용 디코딩은 하지 않고 깨진 글자는 버림)
def _decode_user_comment(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip("\x00").strip() or None
    if not isinstance(value, (bytes, bytearray)):
        return str(value)
    head, body = bytes(value[:8]), bytes(value[8:])
    if head.startswith(b"UNICODE"):
        enc = "utf-16-be" if body[:1] == b"\x00" else "utf-16-le"
        text = body.decode(enc, errors="ignore")
    elif head.startswith(b"ASCII") or head.startswith(b"\x00" * 8) or head.startswith(b"JIS"):
        text = body.decode("utf-8", errors="ignore")
    else:
        text = bytes(value).decode("utf-8", errors="ignore")
    return text.strip("\x00").strip() or None


# 화면에 보일 카메라 이름
# 1. Model 이 Make 로 시작하면(예: "Canon" + "Canon EOS R5") 한 번만 씀
def _camera_name(make: str, model: str) -> str:
    if model.lower().startswith(make.lower()):
        return model
    return f"{make} {model}"


# ── 삼성 SEF ────────────────────────────────────────────

# 삼성 갤러리 편집 흔적이 있는지 (JPEG 파일 끝 SEF 영역의 항목 이름에 PhotoEditor_Re_Edit_Data)
# 1. JPEG(FFD8 시작)만 봄 → PNG 등에 SEFT 꼬리가 붙어 있어도 False
# 2. 끝 8바이트 = 크기(4, LE) + "SEFT" → 표 시작 = 파일 길이 - 8 - 크기, 거기에 "SEFH" + 버전(4) + 항목 수(4) + 항목 12바이트씩
#    크기는 항목 표 크기라서 12 + 12×항목 수 ≤ 크기 ≤ 12 + 12×64 가 아니면 False, 항목 수 64 초과도 False
# 3. 항목 = 종류(4)·offset(4)·length(4) → 항목 블록 = 표 시작 - offset, 블록 4~8바이트 = 이름 길이(LE), 그 뒤 이름
#    블록이 파일 앞을 넘거나 이름 길이가 256 초과·표를 넘으면 그 항목만 건너뜀 (offset 상한 없음, 블록은 파일 어디에 있어도 됨)
#    이름 길이 두 조건은 결과가 아니라 읽는 크기 상한용 (길이가 24 가 아니면 어차피 이름 비교에서 False)
# 4. 읽는 범위: 끝 8바이트 + 항목 표(최대 780바이트) + 항목마다 이름 앞 8바이트·이름(최대 256)만 → 큰 파일에서도 작은 조각만 읽음
# 5. 깨진·잘린 SEF, 예외는 모두 False → 밖으로 던지지 않고 파싱 오류로도 세지 않음
def _has_samsung_edit(raw: bytes) -> bool:
    try:
        if raw[:2] != b"\xff\xd8" or len(raw) < 8 or raw[-4:] != _SEF_TAIL:
            return False
        (size,) = struct.unpack("<I", raw[-8:-4])
        start = len(raw) - 8 - size
        if start < 0 or raw[start:start + 4] != _SEF_HEAD:
            return False
        (count,) = struct.unpack("<I", raw[start + 8:start + 12])
        if count > MAX_SEF_ENTRIES or not (12 + 12 * count <= size <= 12 + 12 * MAX_SEF_ENTRIES):
            return False
        for i in range(count):
            pos = start + 12 + 12 * i
            _kind, offset, _length = struct.unpack("<III", raw[pos:pos + 12])
            block = start - offset
            if block < 0:
                continue
            (name_len,) = struct.unpack("<I", raw[block + 4:block + 8])
            if name_len > MAX_SEF_NAME_LEN or block + 8 + name_len > start:
                continue
            if raw[block + 8:block + 8 + name_len] == _SEF_EDIT_NAME:
                return True
        return False
    except Exception:
        return False


# ── 공통 ────────────────────────────────────────────────

# 키워드 표에서 처음 맞는 도구 이름 찾기
# 1. 64KB 에서 자르고 소문자로 바꿔 표 순서대로 비교 → 도구 이름 또는 None
def _search(text: str | None, table: tuple[tuple[re.Pattern[str], str], ...]) -> str | None:
    if not text:
        return None
    lower = text[:MAX_TEXT_CHARS].lower()
    for pattern, name in table:
        if pattern.search(lower):
            return name
    return None


# AI 도구 키워드 찾기 (강한 키워드, allow_weak=True 면 약한 키워드까지)
# 1. 강한 표를 먼저 봄 → "Adobe Firefly" 는 약한 "Firefly" 가 아니라 강한 "Adobe Firefly" 로 나옴
def _match_ai(text: str | None, allow_weak: bool = False) -> str | None:
    return _search(text, _AI_STRONG) or (_search(text, _AI_WEAK) if allow_weak else None)


# 약한 키워드만 찾기
# 1. EXIF Software 에서 카메라 정보와 함께 판단하려고 따로 씀
def _match_weak(text: str | None) -> str | None:
    return _search(text, _AI_WEAK)


# 사람 칸 글들에서 처음 보이는 강한 키워드 (참고용 "언급")
# 1. 약한 키워드는 보지 않음 → "A firefly at dusk" 는 언급으로도 남기지 않음
# 2. 결과는 -1 근거가 아님 → _analyze 에서 최종 문구가 "언급" 일 때만 ai_tag_found 에 씀
def _first_match(texts: list[str | None]) -> str | None:
    for text in texts:
        tool = _match_ai(text)
        if tool:
            return tool
    return None


# 편집 프로그램 흔적인지 확인
# 1. Software 글자를 _EDITING_KEYWORDS 와 단어 경계로 비교 → 맞으면 중립 + "편집 프로그램 사용 흔적" 문구 (카메라 정보도 있으면 DETAIL_EDITING_CAMERA)
def _is_editing(software: str | None) -> bool:
    if not software:
        return False
    lower = software[:MAX_TEXT_CHARS].lower()
    return any(p.search(lower) for p in _EDITING_KEYWORDS)


# URL·경로의 마지막 부분 꺼내기
# 1. "http://cv.iptc.org/.../trainedAlgorithmicMedia" → "trainedAlgorithmicMedia" (대소문자는 그대로)
def _last_segment(value: str) -> str:
    return value.strip().rstrip("/").rsplit("/", 1)[-1]


# 어떤 값이든 문자열로 바꾸기
# 1. bytes 는 utf-8 로 읽고 깨진 글자는 버림 → 이상한 바이트가 와도 예외 없이 비교·저장 가능
def _to_text(value: Any) -> str:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="ignore")
    return str(value)


# raw_tags 에 한 칸 넣기
# 1. 200자에서 자름 → 디버깅용으로 충분하고 메모리를 아낌
# 2. 키 이름에 gps 가 있으면 넣지 않음 → allowlist 밖 위치 정보가 실수로 들어오는 것까지 막는 이중 안전장치
def _put_raw(raw_tags: dict[str, str], key: str, value: Any) -> None:
    if value is None or "gps" in key.lower():
        return
    try:
        raw_tags[key] = _to_text(value)[:RAW_TAG_MAX_LEN]
    except Exception:
        pass
