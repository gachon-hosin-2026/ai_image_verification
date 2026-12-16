# 서버 설정을 불러오는 코드
# 1. .env 파일(없으면 OS 환경 변수)에서 값을 읽음. 그래서 .env 만 고치면 서버 동작이 바뀜
# 2. 다른 파일들은 get_settings() 로 이 설정을 가져다 씀
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# 자주 쓰는 폴더 경로
# 1. BASE_DIR = backend 폴더. 실행 위치와 상관없이 항상 같은 경로를 가리킴
BASE_DIR = Path(__file__).resolve().parents[2]
APP_DIR = BASE_DIR / "app"
RESULTS_DIR = APP_DIR / "static" / "results"
MODELS_DIR = BASE_DIR / "models"


# 서버 설정 값 목록 (.env 의 같은 이름 값이 있으면 그 값을 씀)
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    APP_VERSION: str = "1.0.0"
    PORT: int = 8000
    USE_MOCK_PIPELINE: bool = True
    MOCK_SCORE_MODE: Literal["fixed", "hash"] = "fixed"

    # Mock 모드에서 딥러닝(Stage 3) 진짜로 돌리기
    # 1. true 이고 models/ 에 ONNX_MODEL_FILE 이 있으면 Mock 결과의 딥러닝 줄·실사 확률·히트맵이 실제 모델 값이 됨 (점수는 계속 Mock)
    # 2. 기본은 꺼 둠 (Git 에는 모델 파일이 없어서): 재학습 모델(exp013, ml/experiments/reports/exp013.md)의 detector.onnx 를
    #    models/ 에 넣었으면 .env 에서 true 로 켬. 예전 모델(PR #18, exp002)은 편향으로 판정이 반대라 쓰지 않음
    MOCK_STAGE3: bool = False

    # 비어 있으면 backend/app.db (SQLite) 사용
    DATABASE_URL: str = ""

    # "*" 또는 쉼표로 구분한 주소 목록
    ALLOW_ORIGINS: str = "*"

    CACHE_MATCH: Literal["phash", "sha256", "off"] = "phash"

    # 보안
    # 1. ACCESS_KEY: 비어 있으면 키 검사 안 함. 외부 공개(터널) 때는 반드시 설정
    # 2. RATE_LIMIT_PER_MIN: 같은 IP 의 분석 요청(POST) 분당 최대 횟수. 0 이면 제한 없음
    ACCESS_KEY: str = ""
    RATE_LIMIT_PER_MIN: int = 20

    # 동시 분석 수 제한 (core/concurrency.py)
    # 1. MAX_CONCURRENT_ANALYSES: 동시에 돌리는 분석 수. 나머지는 줄 서서 기다림. 0 이면 제한 없음
    #    → 서버 vCPU 수 정도가 알맞음 (부하 테스트: 동시 요청 1개당 메모리 약 100MB)
    # 2. MAX_QUEUED_ANALYSES: 기다리는 요청 최대 수. 넘으면 503 SERVER_BUSY. 0 이면 제한 없음
    MAX_CONCURRENT_ANALYSES: int = 4
    MAX_QUEUED_ANALYSES: int = 16

    MAX_UPLOAD_MB: int = 20
    URL_FETCH_TIMEOUT_SEC: float = 10.0

    # 실제 모드 점수 방식 (pipeline/stage4_ensemble.py)
    # 1. dl (기본): 딥러닝 실사 확률 × 100 + 메타데이터 가감점. 메타 분류기 파일 필요 없음
    #    → 딥러닝 exp023 에서는 메타 분류기가 AUC 를 바꾸지 못함 (ml exp026, 이슈 #108: 애매한 구간 사진이 1~3%)
    # 2. meta: 메타 분류기(META_CLASSIFIER_FILE)로 점수. Stage 1~3 값을 모두 씀
    #    → 파일이 없거나, 구간 제한이 없거나, 다른 딥러닝 모델로 학습한 파일이면 경고를 남기고 dl 방식으로 시작
    SCORE_MODE: Literal["dl", "meta"] = "dl"

    # 학습 데이터 내보내기 폴더 (core/train_export.py)
    # 1. 결과 화면 설문에서 사진 학습 데이터 동의를 하면 원본, 분석 결과, 설문 답을 이 폴더에 복사함
    # 2. 구글 드라이브 데스크톱 앱이 동기화하는 폴더로 지정하면 드라이브에 올라감
    # 3. 비어 있으면 폴더로 복사하지 않음. 그래도 동의 여부와 설문 답은 DB 에 저장됨
    TRAIN_EXPORT_DIR: str = ""

    # 첫 화면 "이 사진은 안전할까요?" 예시 목록 파일 (api/v1/showcase.py)
    # 1. backend/ 기준 경로 또는 절대 경로. ["검사번호", ...] JSON
    # 2. 파일이 없으면 저장소에 든 기본 예시 8장을 보여줌 (core/showcase_examples.py). 예시를 바꾸고 싶은 서버만 만들면 됨
    SHOWCASE_FILE: str = "showcase.json"

    ONNX_MODEL_FILE: str = "detector.onnx"
    META_CLASSIFIER_FILE: str = "meta_xgb.joblib"  # SCORE_MODE=meta 일 때만 씀 (10_meta_experiment.py --save). Git 에 없음

    # 업로드 최대 크기 (MB → 바이트)
    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024

    # DB 주소 (비어 있으면 backend/app.db SQLite)
    @property
    def database_url(self) -> str:
        return self.DATABASE_URL or f"sqlite:///{(BASE_DIR / 'app.db').as_posix()}"

    # ALLOW_ORIGINS 문자열 → 주소 목록 (비면 전체 허용)
    @property
    def allow_origins_list(self) -> list[str]:
        items = [o.strip() for o in self.ALLOW_ORIGINS.split(",") if o.strip()]
        return items or ["*"]

    # 접근 키 검사를 하는지 (ACCESS_KEY 가 있으면 함)
    @property
    def auth_enabled(self) -> bool:
        return bool(self.ACCESS_KEY)

    # /health 에 보여줄 서버 모드 (mock / production)
    @property
    def mode(self) -> str:
        return "mock" if self.USE_MOCK_PIPELINE else "production"


# 설정 객체를 한 번만 만들어서 재사용
@lru_cache
def get_settings() -> Settings:
    return Settings()
