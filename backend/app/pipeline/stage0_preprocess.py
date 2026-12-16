# Stage 0 — 이미지 전처리 코드 (동작하는 구현)
# 1. 파일 헤더 검사 → 이미지 디코딩 → pHash/SHA-256 계산
# 2. 이미지를 두 갈래로 나눔(Dual-Path)
#    - original_rgb : 크기·화질을 그대로 둔 원본 → Stage 1·2(메타데이터·포렌식)에서 사용
#    - model_tensor : 224x224 로 줄인 텐서 → Stage 3 예비용으로 사용 (원본을 못 쓸 때만)
#    그래서 리사이즈 때문에 FFT·ELA 흔적이 사라지는 문제를 막음
# 3. URL 입력은 안전한 스크래퍼로 이미지를 받아온 뒤 같은 과정을 거침
from __future__ import annotations

import hashlib
import io
import logging
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin

import httpx
import imagehash
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.errors import ErrorCode
from app.core.security import SecurityError, require_allowed_image, too_large_message, validate_public_url

# 경고 로그 (EXIF 회전 실패 등)
# 1. 회전에 실패해도 분석은 계속하고 원인만 서버 로그에 남김 → 깨진 EXIF 사진 하나로 분석이 멈추지 않음
logger = logging.getLogger(__name__)

MODEL_INPUT_SIZE = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_PIXELS = 60_000_000  # 약 60MP 초과 이미지 거부 (압축 폭탄 방지)
MAX_HTML_BYTES = 5 * 1024 * 1024
MAX_REDIRECTS = 5
URL_TOTAL_TIMEOUT_FACTOR = 3  # URL 가져오기 전체 시간 한도 = 한 번 읽기 timeout × 3
# 요청 이름표 (User-Agent)
# 1. "프로그램이름/버전 (+연락처 주소)" 형식 → 위키미디어처럼 연락처 없는 봇 요청을 403 으로 막는 사이트도 받아 줌
USER_AGENT = "AuthenticityChecker/1.0 (+https://github.com/gachon-hosin-2026/ai_image_verification)"
# 받을 수 있다고 알리는 형식 (Accept)
# 1. image/avif는 넣지 않음 → 우리는 JPEG, PNG, WEBP만 읽는데, 넣으면 요청에 맞춰 형식을 바꿔 주는 사진 서버가
#    .jpg 주소에서도 AVIF를 보내서 "지원하지 않는 파일 형식"으로 실패함 (이슈 #114)
# 2. 나머지는 예전 값 그대로 → 형식을 바꿔 주지 않는 사이트는 받는 파일이 똑같음
ACCEPT = "text/html,image/webp,image/*,*/*;q=0.8"
# 사이트가 외부 요청을 막을 때 (401·403) 보여 줄 문구 → 사용자가 바로 할 수 있는 다른 방법을 알려 줌
BLOCKED_MESSAGE = "이 사이트는 외부에서 사진을 가져가는 것을 막고 있습니다. 사진을 저장한 뒤 파일로 올려 주세요."

Image.MAX_IMAGE_PIXELS = MAX_PIXELS

# Pillow 형식 이름 → MIME (헤더 검사와 비교)
# 1. MPO = JPEG 뒤에 사진을 더 붙인 형식 (아이폰·갤럭시 인물 모드의 깊이 지도 등). 첫 장은 보통 JPEG 그대로
#    → Pillow 는 "MPO" 라고 부르지만 파일 헤더는 JPEG → JPEG 로 봄 (없으면 이런 폰 사진이 "형식 불일치" 400 으로 거부됨)
_PIL_FORMAT_TO_MIME = {"JPEG": "image/jpeg", "MPO": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
_MIME_TO_EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


# 전처리 결과 묶음 (다음 Stage 들이 여기서 필요한 값을 꺼내 씀)
@dataclass
class PreprocessResult:
    raw_bytes: bytes            # 업로드 원본 바이트 그대로 (ELA·EXIF 분석용)
    mime: str
    ext: str
    original_rgb: np.ndarray    # (H, W, 3) uint8 — 리사이즈 금지
    model_tensor: np.ndarray    # (1, 3, 224, 224) float32 — Stage 3 예비용 (원본을 못 쓸 때만)
    width: int
    height: int
    sha256: str
    phash: str
    exif_bytes: bytes | None
    source_url: str | None = None


# 이미지 바이트 → PreprocessResult
# 1. 헤더 검사 후 PIL 로 디코딩. 깨진 파일·너무 큰 해상도는 400
# 2. 헤더 형식과 실제 디코딩 형식이 다르면 400 (위장 파일 차단)
# 3. exif_bytes 는 회전 전 원본 정보에서 꺼냄 → Stage 1 이 원본 EXIF 를 그대로 봄
# 4. EXIF Orientation(사진 방향) 대로 돌린 뒤 RGB 로 바꿈 → original_rgb·model_tensor·phash·width/height 는 모두 회전 후 기준
#    → 브라우저도 원본을 EXIF 대로 돌려 보여주므로 화면의 원본과 ELA·Grad-CAM 방향이 같음
#    → 회전은 픽셀 값을 바꾸지 않음 (리사이즈·재압축 없음). 단 ELA 는 저장 방향으로 계산 (stage2 참고)
# 5. raw_bytes(원본 저장·SHA-256)는 그대로 → 원본 파일은 한 바이트도 바뀌지 않음
def preprocess_bytes(raw: bytes, source_url: str | None = None) -> PreprocessResult:
    mime = require_allowed_image(raw)

    try:
        img = Image.open(io.BytesIO(raw))
        # Pillow 는 MAX_IMAGE_PIXELS 의 2배를 넘어야 오류, 그 사이는 경고만 → 픽셀 수를 직접 확인해 한도를 그대로 지킴 (보안 감사, 이슈 #116)
        if img.width * img.height > Image.MAX_IMAGE_PIXELS:
            raise Image.DecompressionBombError("pixel limit")
        img.load()
    except Image.DecompressionBombError as e:
        raise SecurityError("이미지 해상도가 너무 큽니다.", code=ErrorCode.INVALID_FILE_TYPE) from e
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise SecurityError("이미지 파일이 손상되었거나 읽을 수 없습니다.", code=ErrorCode.INVALID_FILE_TYPE) from e

    if _PIL_FORMAT_TO_MIME.get(img.format or "") != mime:
        raise SecurityError("파일 헤더와 실제 이미지 형식이 일치하지 않습니다.", code=ErrorCode.INVALID_FILE_TYPE)

    exif_bytes = img.info.get("exif")  # 회전 전 원본 EXIF
    img = _apply_exif_rotation(img)    # 같은 이름에 다시 담음 → 회전 전 이미지는 바로 메모리에서 풀림
    rgb_img = img.convert("RGB")
    original_rgb = np.asarray(rgb_img, dtype=np.uint8).copy()
    height, width = original_rgb.shape[:2]

    return PreprocessResult(
        raw_bytes=raw,
        mime=mime,
        ext=_MIME_TO_EXT[mime],
        original_rgb=original_rgb,
        model_tensor=_to_model_tensor(rgb_img),
        width=width,
        height=height,
        sha256=hashlib.sha256(raw).hexdigest(),
        phash=str(imagehash.phash(rgb_img)),
        exif_bytes=exif_bytes,
        source_url=source_url,
    )


# EXIF Orientation(사진 방향) 대로 픽셀 돌리기
# 1. 방향 값이 2~8 일 때만 ImageOps.exif_transpose 로 회전·뒤집기
#    → 없거나 1(정상)이면 원래 이미지를 그대로 돌려줌 (exif_transpose 는 이때도 전체 사본을 만들어서 60MP 면 약 180MB 낭비)
# 2. 깨진 EXIF 로 예외가 나면 회전 없이 원래 이미지를 돌려주고 경고 로그 → 분석은 계속됨
# 3. ELA 는 저장 방향으로 계산 (stage2 참고) → 돌린 픽셀로 재압축하면 양자화 방향이 달라져 잔차가 바뀌기 때문
def _apply_exif_rotation(img: Image.Image) -> Image.Image:
    try:
        if _orientation(img) not in range(2, 9):
            return img
        return ImageOps.exif_transpose(img)
    except Exception:
        logger.warning("EXIF 회전 보정 실패 (회전 없이 계속)", exc_info=True)
        return img


# EXIF Orientation 값 읽기 (exif_transpose 와 같은 getexif().get(0x0112, 1))
# 1. 깨진 EXIF 로 예외가 나면 1 → 회전하지 않음
def _orientation(img: Image.Image) -> int:
    try:
        return int(img.getexif().get(0x0112, 1))
    except Exception:
        return 1


# 딥러닝 예비용 텐서 만들기 (Stage 3 는 원본을 못 쓸 때만 씀, stage3_model.run_model)
# 1. 224x224 리사이즈 → 0~1 정규화 → ImageNet 평균/표준편차 정규화 → (1, 3, H, W)
# 2. 원본 배열과 메모리를 공유하지 않는 별도 사본. 그래서 원본이 절대 바뀌지 않음
def _to_model_tensor(rgb_img: Image.Image) -> np.ndarray:
    resized = rgb_img.resize(MODEL_INPUT_SIZE, Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)


# 웹페이지 HTML 에서 대표 이미지 주소 찾기
# 1. og:image → twitter:image → 첫 번째 <img> 순서로 찾음
class _ImageMetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.og: str | None = None
        self.twitter: str | None = None
        self.first_img: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta":
            key = (a.get("property") or a.get("name") or "").lower()
            if key in ("og:image", "og:image:url", "og:image:secure_url") and not self.og:
                self.og = a.get("content") or None
            elif key in ("twitter:image", "twitter:image:src") and not self.twitter:
                self.twitter = a.get("content") or None
        elif tag == "img" and not self.first_img:
            self.first_img = a.get("src") or a.get("data-src") or None

    @property
    def best(self) -> str | None:
        return self.og or self.twitter or self.first_img


# 안전하게 URL 내용 받아오기
# 1. 리다이렉트를 자동으로 따라가지 않고 직접 따라감. 그래서 매번 SSRF 검사를 다시 할 수 있음
# 2. 받는 도중 max_bytes 를 넘으면 413
# 3. deadline(time.monotonic 기준)을 넘으면 중단 → httpx timeout 은 한 번 읽을 때마다라서, 아주 천천히 보내는 서버가
#    분석 자리를 몇 시간씩 잡고 있지 못하게 전체 시간을 따로 셈 (보안 감사, 이슈 #116)
def _safe_get(client: httpx.Client, url: str, max_bytes: int, deadline: float) -> tuple[bytes, str, str]:
    for _ in range(MAX_REDIRECTS + 1):
        _check_deadline(deadline)
        validate_public_url(url)
        with client.stream("GET", url) as resp:
            if resp.is_redirect:
                url = urljoin(url, resp.headers.get("location", ""))
                continue
            if resp.status_code in (401, 403):
                raise SecurityError(BLOCKED_MESSAGE, code=ErrorCode.IMAGE_EXTRACT_FAILED)
            if resp.status_code >= 400:
                raise SecurityError(f"URL에서 콘텐츠를 가져오지 못했습니다. (HTTP {resp.status_code})", code=ErrorCode.IMAGE_EXTRACT_FAILED)
            buf = bytearray()
            for chunk in resp.iter_bytes():
                _check_deadline(deadline)
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise SecurityError(too_large_message(max_bytes), code=ErrorCode.FILE_TOO_LARGE)
            return bytes(buf), resp.headers.get("content-type", "").lower(), str(resp.url)
    raise SecurityError("리다이렉트 횟수가 너무 많습니다.", code=ErrorCode.IMAGE_EXTRACT_FAILED)


# URL 가져오기 전체 시간 초과 확인 (문구는 httpx 시간 초과와 같음)
def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise SecurityError("URL 응답 시간이 초과되었습니다.", code=ErrorCode.IMAGE_EXTRACT_FAILED)


# 뉴스/커뮤니티 URL 또는 이미지 직링크에서 이미지 가져오기
# 1. HTML 이면 대표 이미지 주소를 찾아서 한 번 더 요청
# 2. 이미지면 바로 사용
# 3. 반환: (이미지 바이트, 실제 이미지 URL)
# 4. 전체 시간 한도는 timeout × URL_TOTAL_TIMEOUT_FACTOR (기본 10초 × 3 = 30초, 페이지 + 이미지 + 리다이렉트 모두 포함)
def fetch_image_from_url(url: str, max_bytes: int, timeout: float) -> tuple[bytes, str]:
    deadline = time.monotonic() + timeout * URL_TOTAL_TIMEOUT_FACTOR
    headers = {"User-Agent": USER_AGENT, "Accept": ACCEPT}
    try:
        with httpx.Client(follow_redirects=False, timeout=timeout, headers=headers) as client:
            body, ctype, final_url = _safe_get(client, url, max(max_bytes, MAX_HTML_BYTES), deadline)
            if "html" in ctype:
                parser = _ImageMetaParser()
                parser.feed(body.decode("utf-8", errors="ignore"))
                if not parser.best:
                    raise SecurityError("페이지에서 분석할 이미지를 찾지 못했습니다.", code=ErrorCode.IMAGE_EXTRACT_FAILED)
                img_url = urljoin(final_url, parser.best)
                body, _, final_url = _safe_get(client, img_url, max_bytes, deadline)
            elif len(body) > max_bytes:
                raise SecurityError(too_large_message(max_bytes), code=ErrorCode.FILE_TOO_LARGE)
    except httpx.TimeoutException as e:
        raise SecurityError("URL 응답 시간이 초과되었습니다.", code=ErrorCode.IMAGE_EXTRACT_FAILED) from e
    except httpx.HTTPError as e:
        raise SecurityError("URL에 연결하지 못했습니다.", code=ErrorCode.IMAGE_EXTRACT_FAILED) from e

    require_allowed_image(body)
    return body, final_url


# SNS 재압축 흉내내기 (재압축 스트레스 테스트용)
# 1. 메모리 안에서 EXIF 방향대로 돌림 → 50% 축소 → JPEG 품질 75 로 저장
# 2. EXIF 를 넣지 않음. 그래서 카카오톡·인스타처럼 메타데이터가 사라진 상태가 됨
#    → 방향 정보도 없어지므로 미리 돌려서 저장해야 재압축본이 바로 선 상태로 보임
def simulate_sns_recompression(raw: bytes, scale: float = 0.5, quality: int = 75) -> bytes:
    img = _apply_exif_rotation(Image.open(io.BytesIO(raw))).convert("RGB")
    new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    img = img.resize(new_size, Image.Resampling.BILINEAR)
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality)
    return out.getvalue()
