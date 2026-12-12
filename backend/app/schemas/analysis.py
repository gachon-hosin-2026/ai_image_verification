# API 요청/응답 형식을 정의하는 코드 (명세서 Section 5 고정 계약)
# 1. 여기 적힌 필드 이름·타입대로만 JSON 이 나감. 그래서 프론트엔드는 이 형식만 믿고 개발하면 됨
# 2. 필드를 바꾸면 프론트엔드가 깨지므로 팀 합의 없이 수정 금지
from enum import Enum

from pydantic import BaseModel, Field, HttpUrl


# 4등급 (점수 구간)
class Grade(str, Enum):
    SAFE_LIKELY_REAL = "SAFE_LIKELY_REAL"                              # 80–100 실사 유력 / 안전
    CAUTION_EDITED_OR_RECOMPRESSED = "CAUTION_EDITED_OR_RECOMPRESSED"  # 55–79 편집·재압축 의심 (Gray Zone)
    WARNING_AI_SUSPECTED = "WARNING_AI_SUSPECTED"                      # 30–54 AI 생성 의심 / 경고
    DANGER_HIGHLY_LIKELY_AI = "DANGER_HIGHLY_LIKELY_AI"                # 0–29 AI 생성 매우 유력 / 위험


# 조작 범위
class ManipulationScope(str, Enum):
    LIKELY_AUTHENTIC = "LIKELY_AUTHENTIC"            # 실사 유력
    LOCAL_EDIT_SUSPECTED = "LOCAL_EDIT_SUSPECTED"    # 부분 보정·합성 의심
    GLOBAL_AI_GENERATED = "GLOBAL_AI_GENERATED"      # AI 전면 생성 의심


# 피드백 선택지 (이미지 종류)
# 1. REAL / AI / EDITED / UNKNOWN: 결과 화면 설문의 "실제 사진" / "AI로 만든 이미지" / "AI로 일부만 고친 사진" / "잘 모르겠어요"
# 2. CORRECT(판정이 맞아요): 예전 버튼 값. 예전 기록과 예전 요청을 위해 남겨 둠 (새 설문은 안 씀)
class UserLabel(str, Enum):
    REAL = "REAL"
    AI = "AI"
    CORRECT = "CORRECT"
    EDITED = "EDITED"
    UNKNOWN = "UNKNOWN"


# 설문: 만든 도구 (이미지 종류가 AI 또는 EDITED 일 때만 저장)
class Generator(str, Enum):
    CHATGPT = "CHATGPT"
    GEMINI = "GEMINI"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


# 설문: 이미지를 받은 경로 (분석하기 2단계 "사진 출처"에서 고른 값을 그대로 받음, frontend/src/lib/sources.ts 와 같은 값)
class ImageRoute(str, Enum):
    CAMERA = "camera"        # 직접 찍은 원본
    KAKAOTALK = "kakaotalk"  # 카카오톡으로 받음
    SNS = "sns"              # 인스타그램, 페이스북 등
    WEB = "web"              # 웹사이트에서 저장
    CAPTURE = "capture"      # 화면 캡처
    UNKNOWN = "unknown"      # 잘 모르겠음


# 설문: 결과 평가
class ResultCheck(str, Enum):
    RIGHT = "RIGHT"
    WRONG = "WRONG"
    UNSURE = "UNSURE"


# ── 응답 ──
class Metrics(BaseModel):
    dl_human_prob: float
    fft_hf_ratio: float
    fft_slope: float
    ela_mean: float
    ela_std: float
    ela_top5_concentration: float
    # meta_status_code: Stage 1 메타데이터 판정 (-1 / 0 / +1)
    # 1. -1 = 기계 칸(EXIF Software·XMP CreatorTool·PNG 생성 도구 키)의 AI 도구 흔적, 또는 C2PA·IPTC AI 생성 표시
    # 2.  0 = 중립 (메타데이터 없음·SNS 재전송·편집 흔적·파싱 오류·설명의 AI 도구 언급·C2PA 서명 실패·읽기 실패·원격 정보) → 절대 감점하지 않음
    # 3. +1 = 카메라 촬영 정보(EXIF, 편집 프로그램 Software·삼성 갤러리 편집 흔적 없음) 또는 C2PA 카메라 촬영 서명
    meta_status_code: int


# 점수 근거 한 줄 (항목 이름, 가감점, 설명)
class BreakdownItem(BaseModel):
    factor: str   # 한국어
    delta: int    # 점수 기여분 (+/-)
    detail: str   # 한국어


# 화면에 보여줄 이미지 주소 (원본, Grad-CAM, ELA ...)
class VisualArtifacts(BaseModel):
    original_url: str
    gradcam_url: str
    ela_url: str
    # ghost_url: ELA 의심 영역 지도 이미지 (화면 표시 전용, 이슈 #31)
    # 1. JPEG 원본이고 계산·저장에 성공했을 때만 주소, 아니면 None (PNG·WEBP·작은 사진·실패·칠할 곳 없음(DQ 흔적 없음 포함)·24MP 초과)
    # 2. 기본값이 있는 추가 필드 → 이 필드가 없는 예전 캐시 결과·예전 프론트도 그대로 동작
    ghost_url: str | None = None


# 분석 API 응답
class AnalysisResponse(BaseModel):
    analysis_id: str
    cached: bool
    authenticity_score: int = Field(ge=0, le=100)  # 높을수록 실사, 낮을수록 AI (절대 반전 금지)
    grade: Grade
    manipulation_scope: ManipulationScope
    latency_ms: int
    metrics: Metrics
    breakdown: list[BreakdownItem]
    visual_artifacts: VisualArtifacts


# 서버 상태 (/health)
# 1. stages: 분석 단계별 준비 여부 {"dl", "fft", "ela", "exif"} → 프론트가 준비 안 된 단계를 "기능 구현 안됨" 으로 표시
# 2. stages 는 기본값이 있는 추가 필드 → 이 필드를 모르는 예전 프론트·클라이언트도 그대로 동작
class HealthResponse(BaseModel):
    status: str
    mode: str
    version: str
    stages: dict[str, bool] = Field(default_factory=dict)


# 재압축 테스트 API 응답 (원래 점수 ↔ 재압축 뒤 점수)
class RecompressTestResponse(BaseModel):
    analysis_id: str
    original_score: int
    recompressed_score: int
    score_diff: int = Field(description="재압축 점수 - 원본 점수")
    original: AnalysisResponse
    recompressed: AnalysisResponse


# 피드백 API 응답
# 1. saved_for_training: 학습 데이터 폴더에 복사까지 됐는지 (기본값이 있는 추가 필드)
class FeedbackResponse(BaseModel):
    feedback_id: int
    analysis_id: str
    status: str
    saved_for_training: bool = False


# 오류 응답 (팀 가이드 3.4) — 모든 4xx·5xx JSON 이 이 형식
# 1. error_code: 프로그램이 구분하는 영어 코드 (core/errors.py 의 ErrorCode) / message: 화면에 보여줄 한국어
# 2. errors: 422 일 때만 들어가는 필드별 상세 → 다른 오류에는 키 자체가 없음
# 3. Swagger 문서 표시용. 실제 JSON 은 core/errors.py 의 error_response 가 만듦
class ErrorResponse(BaseModel):
    error_code: str
    message: str
    errors: list[dict] | None = None


# ── 요청 ──
class AnalyzeUrlRequest(BaseModel):
    url: HttpUrl
    train_consent: bool = False  # 학습 데이터 활용 동의 (선택)


# 재압축 테스트 요청 (다시 분석할 분석 ID)
class RecompressTestRequest(BaseModel):
    analysis_id: str


# 피드백 요청 (분석 ID + 이미지 종류 + 설문 답 + 학습 데이터 동의)
# 1. generator, route, result_check, train_consent 는 기본값이 있는 추가 필드 → 예전 요청(user_label 만)도 그대로 동작
# 2. train_consent=true 이면 분석 기록에 동의 표시 + 업로드 사진이면 TRAIN_EXPORT_DIR 로 복사
class FeedbackRequest(BaseModel):
    analysis_id: str
    user_label: UserLabel
    comment: str | None = Field(default=None, max_length=2000)
    generator: Generator | None = None
    route: ImageRoute | None = None
    result_check: ResultCheck | None = None
    train_consent: bool = False
