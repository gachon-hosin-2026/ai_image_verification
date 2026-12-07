# 오류 응답 공용 코드 (팀 가이드 3.4 형식 {"error_code", "message"})
# 1. 오류 코드·HTTP 상태·응답 JSON 을 이 파일 한곳에서 정함 → 어디서 오류가 나도 같은 형식으로 나감
# 2. 프론트(api.ts)는 message 를 그대로 화면에 보여줌 → message 는 항상 사용자에게 보여줄 한국어
from __future__ import annotations

import re
from enum import Enum
from typing import Any

from fastapi.responses import JSONResponse


# 오류 코드 목록 (가이드 3.4 표 + Starlette 기본 오류용 3개)
# 1. str Enum 이라 JSON 에는 "INVALID_FILE_TYPE" 같은 글자로 나감 → 오타는 AttributeError 로 바로 드러남
# 2. NOT_FOUND·METHOD_NOT_ALLOWED·BAD_REQUEST 는 없는 주소·잘못된 메서드·본문 파싱 실패용 (가이드 표에 추가 제안분)
class ErrorCode(str, Enum):
    INVALID_FILE_TYPE = "INVALID_FILE_TYPE"
    UNSAFE_URL = "UNSAFE_URL"
    IMAGE_EXTRACT_FAILED = "IMAGE_EXTRACT_FAILED"
    UNAUTHORIZED = "UNAUTHORIZED"
    ANALYSIS_NOT_FOUND = "ANALYSIS_NOT_FOUND"
    ORIGINAL_GONE = "ORIGINAL_GONE"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    RATE_LIMITED = "RATE_LIMITED"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
    MODEL_NOT_READY = "MODEL_NOT_READY"
    SERVER_BUSY = "SERVER_BUSY"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    NOT_FOUND = "NOT_FOUND"
    METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
    BAD_REQUEST = "BAD_REQUEST"


# 오류 코드 → HTTP 상태
# 1. 상태는 이 표에서만 정함 → 같은 코드가 곳곳에서 다른 상태로 나가는 일이 없음 (FILE_TOO_LARGE 는 항상 413)
# 2. status.HTTP_... 상수 대신 숫자 → Starlette 버전마다 상수 이름이 달라(예: 422·413 이름 변경) 예전 버전에서 import 오류로 서버가 안 켜지는 일 방지
ERROR_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_FILE_TYPE: 400,
    ErrorCode.UNSAFE_URL: 400,
    ErrorCode.IMAGE_EXTRACT_FAILED: 400,
    ErrorCode.UNAUTHORIZED: 401,
    ErrorCode.ANALYSIS_NOT_FOUND: 404,
    ErrorCode.ORIGINAL_GONE: 410,
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.VALIDATION_ERROR: 422,
    ErrorCode.RATE_LIMITED: 429,
    ErrorCode.NOT_IMPLEMENTED: 501,
    ErrorCode.MODEL_NOT_READY: 503,
    ErrorCode.SERVER_BUSY: 503,
    ErrorCode.INTERNAL_ERROR: 500,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.METHOD_NOT_ALLOWED: 405,
    ErrorCode.BAD_REQUEST: 400,
}

# 고정 한국어 문구
# 1. 500 은 예외 내용을 숨기고 이 문구만 보냄 → 서버 내부 정보(경로·스택)가 밖으로 새지 않음. 원인은 서버 로그에만
# 2. Starlette 기본 오류(영어 "Not Found" 등)는 코드별 아래 문구로 바꿔서 보냄
INTERNAL_ERROR_MESSAGE = "서버 내부 오류가 발생했습니다. 잠시 후 다시 시도하세요."
VALIDATION_ERROR_MESSAGE = "요청 형식이 올바르지 않습니다. 필드 이름과 값을 확인하세요."
_DEFAULT_MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.NOT_FOUND: "요청한 주소를 찾을 수 없습니다.",
    ErrorCode.METHOD_NOT_ALLOWED: "이 주소에서 허용되지 않는 요청 방식입니다.",
    ErrorCode.BAD_REQUEST: "요청을 처리할 수 없습니다. 보낸 내용을 확인하세요.",
    ErrorCode.UNAUTHORIZED: "접근 키가 필요합니다.",
    ErrorCode.FILE_TOO_LARGE: "파일 크기가 너무 큽니다.",
    ErrorCode.VALIDATION_ERROR: VALIDATION_ERROR_MESSAGE,
    ErrorCode.RATE_LIMITED: "요청이 너무 많습니다. 잠시 후 다시 시도하세요.",
    ErrorCode.NOT_IMPLEMENTED: "아직 구현되지 않은 기능입니다.",
    ErrorCode.MODEL_NOT_READY: "AI 모델이 준비되지 않았습니다.",
    ErrorCode.SERVER_BUSY: "지금 분석 요청이 많습니다. 잠시 후 다시 시도하세요.",
    ErrorCode.INTERNAL_ERROR: INTERNAL_ERROR_MESSAGE,
}


# 사용자에게 보여줄 오류 (모든 의도된 오류의 부모)
# 1. code 는 필수 키워드 인자 → 빠뜨리면 raise 하는 자리에서 TypeError 로 바로 터짐 (조용히 400 으로 넘어가지 않음)
# 2. status_code 는 ERROR_STATUS 에서 꺼냄 → 코드와 상태가 어긋날 수 없음
# 3. main.py 의 전역 핸들러가 {"error_code", "message"} 로 바꿔서 응답
# 4. headers: 응답에 붙일 헤더 (예: 503 SERVER_BUSY 의 Retry-After)
class AppError(Exception):
    # 문구·오류 코드·추가 헤더 저장 (상태 코드는 오류 코드에서 정해짐)
    def __init__(self, message: str, *, code: ErrorCode, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.message = message
        self.code = ErrorCode(code)
        self.status_code = ERROR_STATUS[self.code]
        self.headers = headers


# 오류 응답 JSON 만들기
# 1. {"error_code", "message"} (+ 422 일 때만 "errors") → 다른 키(detail 등)는 넣지 않음
# 2. headers 로 Retry-After·Allow 같은 헤더를 그대로 붙임
# 3. 미들웨어(413·429)처럼 예외 핸들러를 거치지 않는 곳에서도 이 함수를 써서 형식이 같음
def error_response(
    code: ErrorCode,
    message: str,
    *,
    headers: dict[str, str] | None = None,
    errors: list[Any] | None = None,
) -> JSONResponse:
    content: dict[str, Any] = {"error_code": code.value, "message": message}
    if errors is not None:
        content["errors"] = errors
    return JSONResponse(status_code=ERROR_STATUS[code], content=content, headers=headers)


# Starlette·FastAPI HTTPException 의 상태 → 오류 코드
# 1. 우리 코드는 AppError 를 쓰므로 여기로 오는 건 주로 없는 주소(404)·잘못된 메서드(405)·본문 파싱 실패(400)
# 2. 표에 없는 4xx 는 BAD_REQUEST, 5xx 는 INTERNAL_ERROR → 응답 상태는 원래 값 그대로 유지
# 3. 상태만 보고 코드를 정함 (예: 503 → MODEL_NOT_READY, 413 → FILE_TOO_LARGE)
#    → 새로 만드는 오류는 HTTPException 이 아니라 반드시 AppError(문구, code=...) 로 → 상관없는 코드가 붙는 일 방지
_STATUS_TO_CODE: dict[int, ErrorCode] = {
    400: ErrorCode.BAD_REQUEST,
    401: ErrorCode.UNAUTHORIZED,
    404: ErrorCode.NOT_FOUND,
    405: ErrorCode.METHOD_NOT_ALLOWED,
    413: ErrorCode.FILE_TOO_LARGE,
    422: ErrorCode.VALIDATION_ERROR,
    429: ErrorCode.RATE_LIMITED,
    501: ErrorCode.NOT_IMPLEMENTED,
    503: ErrorCode.MODEL_NOT_READY,
}
_HANGUL = re.compile(r"[가-힣]")


# HTTP 상태 코드 → 오류 코드 (표에 없으면 500 이상은 INTERNAL_ERROR, 나머지는 BAD_REQUEST)
def code_for_status(status_code: int) -> ErrorCode:
    if status_code in _STATUS_TO_CODE:
        return _STATUS_TO_CODE[status_code]
    return ErrorCode.INTERNAL_ERROR if status_code >= 500 else ErrorCode.BAD_REQUEST


# HTTPException 의 detail → 보여줄 문구
# 1. 한국어 문구면 그대로 씀 → 혹시 남은 HTTPException(상태, "한국어") 도 문구가 유지됨
# 2. 영어 기본 문구("Not Found" 등)나 글자가 아니면 코드별 한국어 고정 문구로 바꿈
def message_for_http_exception(code: ErrorCode, detail: Any) -> str:
    if isinstance(detail, str) and _HANGUL.search(detail):
        return detail
    return _DEFAULT_MESSAGES.get(code, _DEFAULT_MESSAGES[ErrorCode.BAD_REQUEST])


# HTTPException → JSONResponse (상태는 원래 값, 헤더 유지)
# 1. error_response 는 상태를 코드 표에서 꺼내므로, 표에 없는 상태(예: 409)도 원래 상태로 나가게 따로 만듦
def http_exception_response(status_code: int, detail: Any, headers: dict[str, str] | None) -> JSONResponse:
    code = code_for_status(status_code)
    return JSONResponse(
        status_code=status_code,
        content={"error_code": code.value, "message": message_for_http_exception(code, detail)},
        headers=headers,
    )
