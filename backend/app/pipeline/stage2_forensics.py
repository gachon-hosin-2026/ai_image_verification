# Stage 2 — FFT 주파수 + ELA 압축 잔차 분석 코드 (ELA·FFT 구현 완료)
# 1. 원본 픽셀로 고주파 패턴(FFT)과 재압축 차이(ELA)를 계산함
# 2. ELA 판정은 Stage 5 조작 범위 판정에, 수치는 세부 수치 화면에, ELA 이미지는 화면 표시에 쓰임
#    → 점수에는 SCORE_MODE=meta 일 때만 Stage 4 피처로 들어감 (기본 dl 방식은 점수에 안 씀)
#    → ELA 의심 영역 지도(ghost, 계산은 ela_ghost.py)도 여기서 불러 화면 표시용 이미지만 저장 (점수·수치와 무관)
# 3. 반드시 리사이즈 안 한 원본(original_rgb / raw_bytes)만 사용. 줄이면 흔적이 사라짐
# 4. 어떤 입력이 와도 예외를 밖으로 던지지 않음 → 계산 실패는 중립값(0점)이라서 분석 전체가 멈추지 않음 (Stage 1 과 같은 방식)
# 5. 큰 배열은 정수(uint8·uint16)로만 다루고 통계는 256칸 히스토그램으로 계산 → 메모리가 적게 듦
#    60MP 실측: 입력 외 추가 메모리 약 0.6GB, 약 7.7초 (Linux) / 세로 사진처럼 90도 회전된 사진은 ELA 에서 172MB·약 2초 더 듦
from __future__ import annotations

import io
import logging
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.pipeline import ela_dq, ela_ghost

logger = logging.getLogger(__name__)

# ELA 재압축 설정
# 1. 원본을 JPEG 품질 90, 크로마 서브샘플링 없음(4:4:4)으로 메모리에서 다시 저장 → 색 정보 손실이 잔차에 섞이지 않음
# 2. 이 값이 바뀌면 ela_mean·ela_std 분포가 달라짐 → Stage 4 메타 분류기를 다시 학습해야 함
ELA_JPEG_QUALITY = 90
ELA_SUBSAMPLING = 0

# ELA 통계 설정
# 1. ELA_TOP_FRACTION: 잔차 상위 5% 픽셀의 위치로 ela_top5_concentration 을 계산 → Stage 4 피처·Stage 5 범위 판정에 쓰임
# 2. ELA_ACTIVE_SIGMA: 평균 + 2.5·표준편차보다 밝은 면적 비율 = ela_active_area_ratio → 부분 편집 판정에 쓰임
# 3. ELA_MIN_SIGNAL_FRACTION: 잔차가 0 이 아닌 픽셀이 전체의 0.1% 미만이면 concentration 0
#    → 거의 0 인 사진에서 점 몇 개가 우연히 몰려 실사가 -10 을 받는 것 방지
ELA_TOP_FRACTION = 0.05
ELA_ACTIVE_SIGMA = 2.5
ELA_MIN_SIGNAL_FRACTION = 0.001

# ELA 이미지 표시 설정
# 1. 컬러 잔차를 고정 배율 20 으로 밝게 함 (잔차 × 20, 255 를 넘으면 255) → 잔차 13 이상이면 흰색
# 2. 사진마다 맞춰 늘리던 방식(상위 99.5% 를 255 로)은 잔차가 거의 없는 깨끗한 사진도 잡음이 하얗게 보였음
#    → 고정 배율이면 깨끗한 사진은 어둡고 잔차가 큰 곳만 밝음 + 사진끼리 밝기를 그대로 비교할 수 있음
# 3. 표시용이라 수치(ela_mean 등)·판정에는 영향 없음
ELA_DISPLAY_GAIN = 20

# ELA 계산 가능 크기
# 1. 짧은 변 < 32px 이면 JPEG 8×8 블록이 너무 적어 잔차가 의미 없음 → "계산 불가" (중립)
# 2. 긴 변 > 65500px 이면 Pillow JPEG 저장 한계라 재압축 불가 → "계산 불가" (중립)
ELA_MIN_SIDE = 32
ELA_MAX_SIDE = 65500

# JPEG 부분 편집 판정 기준
# 1. concentration ≥ 0.5 이고 active_area_ratio < 0.15 → 잔차가 좁은 곳에 몰림 → -10 (부분 편집 의심)
# 2. 0.5 는 임시값. 실제 편집 이미지로 실험해서 팀이 다시 정할 것
# 3. 기준을 정할 때 참고할 값: 고르게 퍼진 상위 5% 는 ≈0
#    상위 5% 가 모두 0 아닌 픽셀이면 원 하나에 몰려도 약 0.78 이 최대 (640×480 실측)
#    0 아닌 픽셀이 5% 보다 적으면 고르는 수가 줄어서 더 높게 나옴 (예: 0 배경 위 2% 패치 ≈ 0.86)
ELA_LOCAL_CONCENTRATION_MIN = 0.5
ELA_LOCAL_ACTIVE_MAX = 0.15
ELA_LOCAL_DELTA = -10

# FFT 설정
# 1. FFT_CROP_SIZE: 가운데를 최대 1024×1024 정사각형으로 '잘라서' 계산 (리사이즈 금지)
#    → 1024 보다 작은 이미지는 짧은 변 기준 가운데 정사각형 (원형 평균은 가로·세로 주파수 간격이 같아야 해서)
# 2. FFT_MIN_SIDE: 짧은 변 < 32px 이면 주파수 정보가 너무 적어 "계산 불가" (중립) → ELA_MIN_SIDE 와 같은 기준
# 3. FFT_HF_START: 반경 0.7~1.0 (바깥 30%) 을 고주파로 봄
# 4. FFT_FLAT_EPS: 밝기 차이(최대-최소)가 이보다 작으면 단색으로 보고 "계산 불가" → 계산 오차가 값으로 나오는 것 방지
FFT_CROP_SIZE = 1024
FFT_MIN_SIDE = 32
FFT_HF_START = 0.7
FFT_FLAT_EPS = 1e-6

# FFT 내역서 판정 없음 (이슈 #71) → delta 항상 0, 수치(hf_ratio·slope)만 표시
# 1. 예전 기준(#41·#44): hf_ratio ≥ 0.015 → -5, ≥ 0.0071 → -3 (폰 원본 실사 40장으로 정함)
#    → 이 상수들(FFT_SUSPECT_*·FFT_WEAK_*)은 다른 곳에서 쓰지 않아 지움
# 2. 지운 이유: 넓은 사진으로 다시 재 보니 방향이 거꾸로였음 (AI 가 실사보다 고주파가 적음)
#    → OpenFake core 2974장 + 폰·줌 사진 33장: hf AUC 0.33 (높으면 AI 기준), OpenFake 실사 오판 53%, AI 감점 24%
# 3. 대안 비교(벤치): 고주파 꼬리 상승·고주파 구간 기울기·주기 피크·잔차·타일 스펙트럼 15개 + 두 피처 조합
#    → 합격선(폰·줌 실사 원본 오판 ≤ 5%, SNS 재압축 ≤ 10%, 줌 0, OpenFake 실사 ≤ 10%)을 넘은 최선은
#      "hf_ratio < 0.001143 AND 주기 피크 비율 < 0.002809" 였지만 AI 잡은 비율이 12~14% 뿐
# 4. 기준 정할 때 안 쓴 OpenFake reddit 1199장(튜닝 전): 예전 기준은 실사 오판 23.4%·AI 7.8%,
#    위 조합은 실사 오판 11.0%·AI 31.2% → 미리 정한 기준(실사 오판 ≤ 5%)을 넘어 판정하지 않기로 함
# 5. 측정 데이터 OpenFake 는 CC BY-NC·시험 전용. 기준을 정하는 데는 반으로 나눈 묶음1 만 예외로 씀
#    → 측정 코드는 저장소 밖 벤치(fft_bench), 이슈 #71 에 결과 표

# 내역서 detail 문구 (Stage 5 "ELA 압축 잔차" 줄에 표시)
# 1. 형식·판정마다 하나씩. 손실 압축 원본이 아닌 PNG·WEBP 는 해석이 달라 점수는 주지 않고 참고 문구만
DETAIL_ELA_UNAVAILABLE = "ELA 계산 불가 (중립 처리)"
DETAIL_ELA_LOSSLESS = "무손실 원본(PNG/WEBP)이라 압축 잔차는 참고용"
DETAIL_ELA_LOSSY_WEBP = "WEBP 압축 원본이라 압축 잔차는 참고용"
DETAIL_ELA_LOCAL = "일부 영역에 압축 잔차가 몰려 있음 (부분 편집 의심)"
DETAIL_ELA_UNIFORM = "압축 잔차가 고르게 분포 (특이점 없음)"
DETAIL_FFT_UNAVAILABLE = "FFT 계산 불가 (중립 처리)"
# FFT 수치만 표시 문구 (Stage 5 "FFT 고주파 스펙트럼" 줄, 판정하지 않으므로 계산 불가 아닐 때 항상 이 문구)
# 1. "의심" 단어를 넣지 않음 → 화면이 "의심" 이 든 참고 줄에 주의 점을 띄우므로 FFT 줄에는 점이 안 뜸
# 2. 괄호를 쓰지 않음 → 실제 모드는 Stage 5 가 뒤에 " (참고, 점수 미반영)" 을 붙이므로 괄호가 겹치지 않음
DETAIL_FFT_VALUES_ONLY = "고주파 비율·기울기 수치만 표시, 넓은 사진 시험에서 AI 구분력이 낮아 판정하지 않음"

# ELA 의심 영역 지도(ghost) 이미지 저장 설정 (화면 표시 전용, 이슈 #31)
# 1. JPEG 품질 90·4:2:0 으로 저장 → 12MP 실제 폰 사진 실측: PNG(compress_level=1) 10~15MB·0.3~0.4초 / JPEG 1.4~2.2MB·0.05초
# 2. 분석에는 쓰지 않는 그림이라 JPEG 손실이 결과에 영향 없음 (ELA 이미지는 잔차 그대로 보여야 해서 PNG 유지)
GHOST_IMAGE_QUALITY = 90
GHOST_IMAGE_SUBSAMPLING = 2  # Pillow 값 2 = 4:2:0

# 원본 형식 구분 (_source_kind 결과)
# 1. jpeg 만 감점 판정 / lossless(PNG·WEBP VP8L)·lossy_webp(WEBP VP8) 는 참고 문구 / unknown 은 계산 불가 문구
# 2. WEBP 청크 머리는 최대 64개까지만 따라감 → 청크 길이를 조작한 파일도 바로 끝남
KIND_JPEG = "jpeg"
KIND_LOSSLESS = "lossless"
KIND_LOSSY_WEBP = "lossy_webp"
KIND_UNKNOWN = "unknown"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_RIFF_HEADER = 12  # "RIFF" + 전체 길이(4) + "WEBP" → 첫 청크가 시작하는 위치
_WEBP_MAX_CHUNKS = 64
_ANMF_HEADER = 16  # 애니메이션 프레임 머리(위치·크기·시간·플래그) 길이

# 히스토그램 계산 조각 크기
# 1. np.bincount 는 입력을 int64 로 바꿔서 세므로 400만 개씩 나눠 셈 → 임시 메모리가 조각당 32MB 로 묶임
_HIST_CHUNK = 1 << 22


# Stage 2 결과 묶음 (orchestrator 가 Stage 4·5 로 넘김)
# 1. fft_*·ela_mean·ela_std·ela_top5_concentration 은 Stage 4 피처, *_delta·*_detail 은 Stage 5 내역서 줄
# 2. ela_image_path 는 화면 슬라이더용 ELA 이미지 → 원본과 크기가 항상 같음
# 3. 필드 이름·순서를 바꾸지 말 것 → 새 필드는 맨 끝에 기본값과 함께 (FFT 쪽 코드가 몰라도 안 깨지게)
@dataclass
class ForensicsResult:
    fft_hf_ratio: float            # 고주파 에너지 비율
    fft_slope: float               # 주파수 스펙트럼 기울기 (log-log)
    ela_mean: float
    ela_std: float
    ela_top5_concentration: float  # 잔차 상위 5% 가 몰린 정도 → 부분 편집 판단에 사용
    fft_delta: int                 # breakdown 점수
    fft_detail: str                # 한국어 설명
    ela_delta: int
    ela_detail: str
    ela_image_path: Path           # 저장된 ELA 이미지 경로
    # 잔차가 평균 + 2.5·표준편차를 넘는 면적 비율 (0~1)
    # 새로 넣은 필드라 맨 끝·기본값 0.0 → FFT 쪽 코드가 이 필드를 몰라도 안 깨짐
    ela_active_area_ratio: float = 0.0
    # 저장된 의심 영역 지도(ghost) 이미지 경로 → 저장 못 했거나 계산 안 함(JPEG 아님 등)·칠할 곳 없음(DQ 흔적 없음 포함)·24MP 초과면 None
    # 화면 표시 전용 (점수·판정·Stage 4 피처에 안 쓰임). 맨 끝·기본값 None → 기존 코드가 몰라도 안 깨짐
    ghost_image_path: Path | None = None


# FFT 결과 묶음 (_compute_fft → analyze_forensics)
# 1. hf_ratio·slope 는 Stage 4 피처, delta·detail 은 내역서 "FFT 고주파 스펙트럼" 줄
@dataclass
class FftOutcome:
    hf_ratio: float = 0.0
    slope: float = 0.0
    delta: int = 0
    detail: str = DETAIL_FFT_UNAVAILABLE


# ELA 결과 묶음 (_compute_ela → analyze_forensics)
# 1. 수치 4개는 Stage 4 피처·Stage 5 판정, delta·detail 은 내역서 "ELA 압축 잔차" 줄
# 2. 기본값 = 계산 불가(중립) → 실패 시 그대로 쓰면 됨
@dataclass
class ElaOutcome:
    mean: float = 0.0
    std: float = 0.0
    top5_concentration: float = 0.0
    active_area_ratio: float = 0.0
    delta: int = 0
    detail: str = DETAIL_ELA_UNAVAILABLE


# ELA 통계 4개 (_ela_stats → _ela_verdict)
# 1. 형식과 상관없이 항상 계산 → ElaOutcome 의 수치 칸으로 옮겨져 Stage 4 피처가 됨
@dataclass
class _ElaStats:
    mean: float = 0.0
    std: float = 0.0
    top5_concentration: float = 0.0
    active_area_ratio: float = 0.0


# 포렌식 분석 (Stage 2 진입점)
# 1. 입력: original_rgb(원본 RGB, 리사이즈 안 함), raw_bytes(원본 파일), mime, ela_out_path(ELA 이미지 저장 위치)
# 2. FFT·ELA 를 따로 계산해서 합치기만 함 → 한쪽이 실패해도 다른 쪽 결과는 그대로 씀
# 3. 예외를 밖으로 던지지 않음 → 실패한 쪽은 중립값(0점)으로 들어가서 orchestrator 가 멈추지 않음
# 4. ghost_out_path 를 주면 ELA 다음에 의심 영역 지도(ghost) 이미지도 저장 → 화면 표시 전용, 수치·판정과 무관
#    → 칠할 곳이 있을 때만 저장 (없으면 ghost_image_path None, 이슈 #79)
#    → ELA 큰 배열을 다 버린 뒤에 계산하므로 최대 메모리가 ELA 와 겹치지 않음
def analyze_forensics(
    original_rgb: np.ndarray,
    raw_bytes: bytes,
    mime: str,
    ela_out_path: Path,
    ghost_out_path: Path | None = None,
) -> ForensicsResult:
    fft = _safe_fft(original_rgb)
    ela = _safe_ela(original_rgb, raw_bytes, mime, ela_out_path)
    ghost = _safe_ghost(original_rgb, raw_bytes, mime, ghost_out_path) if ghost_out_path is not None else None
    return ForensicsResult(
        fft_hf_ratio=fft.hf_ratio,
        fft_slope=fft.slope,
        ela_mean=ela.mean,
        ela_std=ela.std,
        ela_top5_concentration=ela.top5_concentration,
        fft_delta=fft.delta,
        fft_detail=fft.detail,
        ela_delta=ela.delta,
        ela_detail=ela.detail,
        ela_image_path=ela_out_path,
        ela_active_area_ratio=ela.active_area_ratio,
        ghost_image_path=ghost,
    )


# FFT 를 예외 없이 부르기
# 1. 실패하면 원인을 경고 로그(exc_info)로 남기고 중립 FftOutcome → 점수 0
def _safe_fft(original_rgb: np.ndarray) -> FftOutcome:
    try:
        return _compute_fft(original_rgb)
    except Exception:
        logger.warning("FFT 계산 실패 (중립 처리)", exc_info=True)
        return FftOutcome()


# ELA 를 예외 없이 부르기
# 1. 실패하면 원인을 경고 로그(exc_info)로 남기고 중립 ElaOutcome → 점수 0
# 2. 원본 크기 검은 PNG 를 저장 시도 → 화면 슬라이더가 깨진 이미지를 보여주지 않음
def _safe_ela(original_rgb: np.ndarray, raw_bytes: bytes, mime: str, ela_out_path: Path) -> ElaOutcome:
    try:
        return _compute_ela(original_rgb, raw_bytes, mime, ela_out_path)
    except Exception:
        logger.warning("ELA 계산 실패 (중립 처리)", exc_info=True)
        _save_blank(original_rgb, ela_out_path)
        return ElaOutcome()


# 의심 영역 지도(ghost) 이미지 만들기 → 저장한 경로 또는 None (계산은 ela_ghost.py)
# 1. JPEG 원본만: _source_kind 가 jpeg 가 아니거나 입력 형태가 이상하면 계산 안 함 → None (이미지 파일도 안 만듦)
# 2. ELA 와 같은 방식으로 저장 방향으로 되돌려 계산(JPEG 격자와 맞춤) → 불투명도 지도만 화면 방향으로 돌려
#    original_rgb 위에 덮음 → 크기·방향이 original_rgb 와 같아서 화면 슬라이더 겹침이 맞음
# 3. 저장은 JPEG 품질 90·4:2:0 (GHOST_IMAGE_* 설명 참고)
# 4. 어떤 예외도 밖으로 던지지 않음 → 경고 로그 + None (반쯤 쓴 파일은 지움) → ELA·FFT 결과와 분석 전체는 그대로
# 5. 24MP(가로×세로 24,000,000) 초과면 계산 전에 건너뜀 → info 로그 + None (ELA·FFT 는 그대로)
#    → 방향을 돌린 사본도 만들지 않아 큰 사진에서 메모리·시간이 늘지 않음 (60MP 실측: ghost 10.4~12.7초·추가 0.40GB)
# 6. JPEG 이면 DQ(이중 압축 흔적, ela_dq.py) 점수도 계산해 ghost 점수와 평균으로 칠함 (이슈 #54)
#    → DQ 가 있고 크기가 같으면 결합 기준 (DQ 판단 보류 칸만 ghost 기준, 설명은 _ghost_alpha_with_dq)
#    → DQ 흔적 없음(표본은 충분한데 이중 압축 무늬가 없음, 대개 고품질로 한 번만 저장)이면 칠하지 않음 (이슈 #73)
#      → 그림을 만들지 않고 ghost 점수도 계산하지 않음 → info 로그 + None (이슈 #79)
#    → DQ 표본 부족·계산 대상 아님·크기 다름·실패면 ghost 점수 + 지금 기준(GHOST_Z_LOW·GHOST_MIN_REGION)
#    → DQ 도 파일에 저장된 방향이라 ghost 점수와 같은 방향 → 아래 화면 방향 회전이 그대로 맞음 (12MP 실측 약 0.35초·추가 최대 85MB)
# 7. 순서 (이슈 #79): ghost_gray(검사 + 밝기) → DQ 상태 → 흔적 없음이면 끝 → ghost 점수 → 불투명도 → 칠할 곳 있으면 저장
#    → DQ 는 ghost_gray 가 None 이 아닐 때만, 사진마다 한 번만 계산 (예전에 ghost 점수가 None 이면 DQ 를 안 부르던 것과 같은 사진들)
#    → 24MP 초과(5번)·JPEG 아님·작음·단색이면 DQ 도 계산하지 않음 (그림 자체가 없음)
#    → DQ 계산 중에는 밝기 배열(H×W 바이트)을 들고 있음
#      → 방향 1 사진은 예전(원본을 그대로 가리킴)보다 DQ 구간에서 그만큼 더 씀, 방향을 돌린 사진은 RGB 사본(3×H×W)을 일찍 버려 덜 씀
#      → 전체 최대 메모리는 ghost 점수 계산 구간이 정해서 늘지 않음
# 8. 칠할 곳이 없으면(불투명도 전부 0, 이유 상관없이) 그림을 저장하지 않음 → info 로그 + None (이슈 #79)
#    → orchestrator 가 ghost_url 을 주지 않아 화면에서 [의심 영역] 탭이 숨겨짐 (칠한 곳 없는 그림을 보여주지 않음)
def _safe_ghost(original_rgb: np.ndarray, raw_bytes: bytes, mime: str, out_path: Path) -> Path | None:
    try:
        if not _is_rgb_uint8(original_rgb):
            return None
        if ela_ghost.too_large(original_rgb.shape[0], original_rgb.shape[1]):
            logger.info(
                "ELA 의심 영역 지도 건너뜀 (%d×%d, %dMP 초과): %s",
                original_rgb.shape[1], original_rgb.shape[0], ela_ghost.GHOST_MAX_PIXELS // 1_000_000, out_path,
            )
            return None
        is_jpeg = _source_kind(raw_bytes, mime) == KIND_JPEG
        orientation = _stored_orientation(raw_bytes) if is_jpeg else 1
        stored = _TO_STORED[orientation](original_rgb) if orientation != 1 else original_rgb
        h, w = stored.shape[0], stored.shape[1]
        gray = ela_ghost.ghost_gray(stored, is_jpeg)
        del stored
        if gray is None:
            return None
        status, dq = _safe_dq(raw_bytes)
        if status == ela_dq.DQ_NO_TRACE:
            logger.info("ELA 의심 영역 지도 칠할 곳 없음 (DQ 흔적 없음, 이미지 없음): %s", out_path)
            return None
        score = ela_ghost.ghost_map_from_gray(gray)
        del gray
        alpha = _ghost_alpha_with_dq(score, dq, h, w)
        del score, dq
        if not alpha.any():
            logger.info("ELA 의심 영역 지도 칠할 곳 없음 (기준 넘는 칸 없음, 이미지 없음): %s", out_path)
            return None
        if orientation != 1:
            alpha = np.ascontiguousarray(_TO_DISPLAY[orientation](alpha))
        shown = ela_ghost.blend_overlay(original_rgb, alpha)
        del alpha
        Image.fromarray(shown).save(
            out_path, format="JPEG", quality=GHOST_IMAGE_QUALITY, subsampling=GHOST_IMAGE_SUBSAMPLING
        )
        return out_path
    except Exception:
        logger.warning("ELA 의심 영역 지도 실패 (이미지 없음): %s", out_path, exc_info=True)
        try:
            Path(out_path).unlink(missing_ok=True)
        except Exception:
            pass
        return None


# ghost 점수 (+ 있으면 DQ 점수) → 저장 방향 불투명도 (h, w) uint8
# 1. DQ 상태·지도는 _safe_ghost 가 _safe_dq 로 한 번 구해서 넘김 (여기서 다시 계산하지 않음, 이슈 #79)
#    → 지도가 있고 ghost 점수와 크기가 같을 때만 combined_alpha
#    → 보류 칸은 ghost z ≥ GHOST_Z_LOW, 나머지는 (ghost + DQ)/2 ≥ GHOST_DQ_Z_LOW, 덩어리는 합쳐서 GHOST_DQ_MIN_REGION 이상
# 2. 크기가 다르면 info 로그 후 ghost 만 (Pillow 디코드 크기와 Stage 0 배열 크기가 다른 드문 파일)
# 3. DQ 흔적 없음(ela_dq.DQ_NO_TRACE)은 여기까지 오지 않음 → _safe_ghost 가 ghost 점수 전에 끝냄 (이슈 #73·#79)
#    → 표본은 충분한데 이중 압축 무늬가 없음 = 대개 고품질(q95 안팎 이상)로 한 번만 저장한 사진
#      → 다시 저장한 적이 없어 압축 흔적 차이로 찾을 편집이 없음 (측정·버린 후보는 ela_ghost GHOST_DQ_* 6번)
#    → 반대는 아님: 한 번만 저장해도 q92 이하면 무늬가 잡혀 결합 경로로 감 (합성 실측 q50~92 ok, q95~100 흔적 없음)
#    → ghost 단독 기준(3·8)은 이런 사진의 질감 차이를 칠했음 (공개 폰 원본 22장 중 18장)
#    → 한계: 편집 후 고품질로 한 번 저장한 사진도 이 경로로 와서 칠하지 않음 (g 벤치 근거는 ela_ghost GHOST_DQ_* 6번)
# 4. 나머지(DQ 표본 부족·계산 대상 아님·실패)는 ghost 만 + 지금 기준 → 예전과 같은 칸
#    → 분기는 dq 지도 유무로만 정함 (흔적 없음은 _safe_ghost 에서 먼저 끝나서 상태는 받지 않음)
# 5. 모든 칸이 보류여도 결합 분기를 탐 → 칸마다 ghost 기준(z ≥ GHOST_Z_LOW)이지만 덩어리는 GHOST_DQ_MIN_REGION(12)
#    → ghost 만 쓸 때(덩어리 GHOST_MIN_REGION 8)보다 작은 덩어리(8~11 블록)를 덜 칠함 (이슈 #70, 측정도 이 규칙으로 함)
def _ghost_alpha_with_dq(score: np.ndarray, dq: tuple[np.ndarray, np.ndarray] | None, h: int, w: int) -> np.ndarray:
    if dq is not None and dq[0].shape == score.shape and dq[1].shape == score.shape:
        return ela_ghost.combined_alpha(score, dq[0], dq[1], h, w)
    if dq is not None:
        logger.info("DQ 지도 크기 %s 가 ghost 지도 %s 와 달라 ghost 만 사용", dq[0].shape, score.shape)
    return ela_ghost.ghost_alpha(score, h, w)


# DQ 상태·점수·판단 보류 칸을 예외 없이 구하기 → (상태, (z, hold) 또는 None)
# 1. ela_dq.dq_map_status 도 예외를 잡지만, 그 밖의 실패까지 여기서 한 번 더 막음 → 경고 로그 + (DQ_FAILED, None) (ghost 만으로 그림)
def _safe_dq(raw_bytes: bytes) -> tuple[str, tuple[np.ndarray, np.ndarray] | None]:
    try:
        return ela_dq.dq_map_status(raw_bytes)
    except Exception:
        logger.warning("DQ 지도 계산 실패 (ghost 만 사용)", exc_info=True)
        return ela_dq.DQ_FAILED, None


# ── FFT ─────────────────────────────────────────────────

# FFT 고주파 분석 (2단계, 이슈 #12)
# 1. 흑백(cv2.cvtColor) → 가운데 정사각형 자르기(최대 1024, 리사이즈 없음) → np.fft.fft2 → fftshift(저주파를 가운데로) → 에너지(|F|²)
# 2. 원형 평균: 중심에서 같은 거리(반올림한 정수 반경)에 있는 에너지를 모음 (정사각형 안에 꽉 차는 원까지)
# 3. hf_ratio = 바깥 30% 반경의 에너지 합 ÷ 전체 에너지 합 (0번 반경 = 평균 밝기는 제외) → 항상 0~1
# 4. slope = log(반경) 과 log(반경별 평균 에너지) 의 np.polyfit 1차 기울기 (log-log, 보통 음수)
# 5. delta·detail 은 _fft_verdict 로 정함 → 판정 없이 항상 0 + 수치만 표시 문구 (이유는 위 상수 주석, 이슈 #71)
# 6. 입력은 읽기만 함. 짧은 변 < 32 이거나 단색이면 "계산 불가" (중립)
#    → 그 밖의 실패는 예외 → _safe_fft 가 잡아서 중립 + 경고 로그
def _compute_fft(original_rgb: np.ndarray) -> FftOutcome:
    side = min(original_rgb.shape[0], original_rgb.shape[1], FFT_CROP_SIZE)
    if side < FFT_MIN_SIDE:
        return FftOutcome(detail=DETAIL_FFT_UNAVAILABLE)

    gray = _fft_gray(_fft_center_square(original_rgb, side))
    if np.ptp(gray) < FFT_FLAT_EPS:
        return FftOutcome(detail=DETAIL_FFT_UNAVAILABLE)

    power = np.abs(np.fft.fftshift(np.fft.fft2(gray))) ** 2
    ring_sum, ring_count = _fft_rings(power)
    hf_ratio = _ratio(_fft_hf_ratio(ring_sum))
    delta, detail = _fft_verdict(hf_ratio)
    return FftOutcome(
        hf_ratio=hf_ratio,
        slope=_finite(_fft_slope(ring_sum, ring_count)),
        delta=delta,
        detail=detail,
    )


# FFT 판정 → (fft_delta, fft_detail)
# 1. 어떤 hf_ratio 든 0 + 수치만 표시 문구 → 점수는 모든 방식에서 그대로
#    → 바뀌는 건 내역서 FFT 줄 (Mock·meta 의 delta −5/−3 → 0, 모든 방식의 문구)
#    → 점수 계산은 fft_delta 를 쓰지 않음 (Mock 은 고정·해시 점수, meta 는 fft_hf_ratio·fft_slope 값만 피처로 씀)
# 2. 인자는 호출 모양을 유지하려고 남김 → 나중에 판정을 다시 넣을 때 여기만 바꾸면 됨
def _fft_verdict(hf_ratio: float) -> tuple[int, str]:
    return 0, DETAIL_FFT_VALUES_ONLY


# 가운데 side×side 정사각형 잘라내기 (픽셀 그대로, 리사이즈 없음)
def _fft_center_square(arr: np.ndarray, side: int) -> np.ndarray:
    h, w = arr.shape[:2]
    top, left = (h - side) // 2, (w - side) // 2
    return arr[top : top + side, left : left + side]


# 흑백(밝기) 배열 (float64)
# 1. cv2.cvtColor(..., COLOR_RGB2GRAY) → Stage 0 이 주는 (H, W, 3) uint8 RGB 기준
# 2. 다른 형태가 오면 cv2 가 예외를 냄 → _safe_fft 가 중립 처리
def _fft_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float64)


# 반경(중심에서의 거리)별 에너지 합계와 칸 수
# 1. 반경은 반올림한 정수, 정사각형 안에 꽉 차는 원(side//2)까지만 씀 → 모서리(대각선 방향)는 방향마다 범위가 달라 제외
def _fft_rings(power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    side = power.shape[0]
    center = side // 2
    yy, xx = np.indices(power.shape)
    radius = np.rint(np.hypot(yy - center, xx - center)).astype(np.int64)
    r_max = side // 2
    inside = radius <= r_max
    ring_sum = np.bincount(radius[inside], weights=power[inside], minlength=r_max + 1)
    ring_count = np.bincount(radius[inside], minlength=r_max + 1)
    return ring_sum, ring_count


# 고주파 에너지 비율 = 바깥 30% 반경의 에너지 합 ÷ 전체 에너지 합
# 1. 0번 반경(평균 밝기)은 사진 밝기일 뿐이라 제외, 합이 0 이하면 0.0
def _fft_hf_ratio(ring_sum: np.ndarray) -> float:
    total = float(ring_sum[1:].sum())
    if total <= 0:
        return 0.0
    start = int(np.ceil(FFT_HF_START * (len(ring_sum) - 1)))
    return float(ring_sum[start:].sum()) / total


# 스펙트럼 기울기 = log(반경) 과 log(반경별 평균 에너지) 의 np.polyfit 1차 기울기 (log-log)
# 1. 0번 반경(log 0)과 에너지가 0 인 반경은 제외, 쓸 수 있는 점이 3개 미만이면 0.0
def _fft_slope(ring_sum: np.ndarray, ring_count: np.ndarray) -> float:
    radius = np.arange(len(ring_sum))
    mean_power = ring_sum / np.maximum(ring_count, 1)
    use = (radius >= 1) & (mean_power > 0)
    if use.sum() < 3:
        return 0.0
    return float(np.polyfit(np.log(radius[use]), np.log(mean_power[use]), 1)[0])


# ── ELA ─────────────────────────────────────────────────

# EXIF Orientation(사진 방향) 값 → 배열 변환 (numpy 뷰, 복사 없음)
# 1. _TO_DISPLAY[o] = Stage 0 의 ImageOps.exif_transpose 와 같은 변환 (파일에 저장된 방향 → 화면 방향)
#    2 좌우 뒤집기 / 3 180도 / 4 상하 뒤집기 / 5 TRANSPOSE / 6 시계 방향 90도 / 7 TRANSVERSE / 8 반시계 방향 90도
# 2. _TO_STORED[o] = 그 반대 (화면 방향 → 저장 방향). 6·8 만 서로 반대이고 나머지는 자기 자신이 반대
#    → test_orientation_tables_match_pillow 가 Pillow Transpose 결과와 픽셀까지 같은지 확인
_TO_DISPLAY = {
    2: lambda a: a[:, ::-1],
    3: lambda a: a[::-1, ::-1],
    4: lambda a: a[::-1],
    5: lambda a: a.swapaxes(0, 1),
    6: lambda a: np.rot90(a, k=-1),
    7: lambda a: a[::-1, ::-1].swapaxes(0, 1),
    8: lambda a: np.rot90(a, k=1),
}
_TO_STORED = {**_TO_DISPLAY, 6: _TO_DISPLAY[8], 8: _TO_DISPLAY[6]}


# 원본 파일에 저장된 EXIF Orientation 값 (1~8, 모르면 1)
# 1. Pillow 로 열어 헤더만 읽고 getexif() 의 0x0112 를 봄 → Stage 0 의 exif_transpose 와 같은 호출이라 같은 값
# 2. PNG 는 열 때 info 에 exif 가 없으면 1 → eXIf 가 픽셀 데이터 뒤에 있는 드문 PNG 때문에 전체를 다시 디코딩하지 않음
#    (Pillow·대부분의 프로그램은 eXIf 를 앞에 씀. 이 경우에만 ELA 가 화면 방향으로 계산됨 = 예전 동작)
# 3. 2~8 이 아니거나 읽다가 예외가 나면 1 → 회전 없이 지금 배열 그대로 계산
def _stored_orientation(raw_bytes: bytes) -> int:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format == "PNG" and "exif" not in img.info:
                return 1
            o = int(img.getexif().get(0x0112, 1))
    except Exception:
        return 1
    return o if o in _TO_STORED else 1


# ELA 계산 흐름
# 1. 형태 확인 → (H, W, 3) uint8 이 아니거나 짧은 변 < 32 / 긴 변 > 65500 이면 계산 불가 + 원본 크기 검은 PNG
# 2. ELA 는 "파일에 저장된 방향" 으로 계산함
#    - Stage 0 이 EXIF 방향대로 돌린 original_rgb 를 다시 저장 방향으로 되돌려 재압축 → 원래 JPEG 8×8 블록·양자화 방향과 맞음
#    - 돌린 채로 재압축하면 양자화 표의 가로/세로가 달라 잔차가 바뀜 (실측: 90도 회전 시 ela_mean 최대 59% 차이)
#    - 화면용 ELA 이미지만 다시 화면 방향으로 돌려 저장 → 크기·방향은 original_rgb 와 같음 (슬라이더 겹침 유지)
#    - 통계 4개는 회전·뒤집기와 무관한 계산이라 저장 방향 잔차로 구해도 그대로 맞음
#      (mean·std·active = 히스토그램, top5 = var_x + var_y 와 hypot(h, w) → 가로·세로를 바꿔도 같음)
# 3. 원본 형식 판별 → 재압축 잔차 → ELA 이미지 저장 → 통계 4개 → 형식별 판정 (수치는 형식과 상관없이 항상 계산)
# 4. 큰 배열은 쓰고 바로 del → 60MP 실측: 입력 외 추가 메모리 약 0.6GB, 약 7.7초 (Linux, 방향 1)
#    방향이 1 이 아니면 저장 방향 입력 사본·화면 방향 ELA 사본이 생김 (60MP 기준 각 172MB, 최대치는 사본 1개만큼 늘어남)
#    → 60MP Windows 실측: 방향 1 = 추가 0.46GB·6.2초 / 방향 6(90도) = 추가 0.64GB·8.5초
def _compute_ela(original_rgb: np.ndarray, raw_bytes: bytes, mime: str, ela_out_path: Path) -> ElaOutcome:
    if not _is_rgb_uint8(original_rgb) or not _ela_size_ok(original_rgb.shape[0], original_rgb.shape[1]):
        _save_blank(original_rgb, ela_out_path)
        return ElaOutcome()

    kind = _source_kind(raw_bytes, mime)
    orientation = _stored_orientation(raw_bytes)
    stored = _TO_STORED[orientation](original_rgb) if orientation != 1 else original_rgb
    diff, gray = _ela_residual(stored)
    del stored
    saved = _save_ela_image(diff, ela_out_path, orientation)  # diff 를 제자리에서 증폭함 → 이후 diff 는 쓰지 않음
    del diff
    if not saved:
        _save_blank(original_rgb, ela_out_path)  # diff 와 원본은 크기가 같음 → 실패해도 같은 크기 검은 PNG 가 남음
    stats = _ela_stats(gray)
    del gray

    delta, detail = _ela_verdict(kind, stats)
    return ElaOutcome(
        mean=stats.mean,
        std=stats.std,
        top5_concentration=stats.top5_concentration,
        active_area_ratio=stats.active_area_ratio,
        delta=delta,
        detail=detail,
    )


# 입력이 (H, W, 3) uint8 인지 확인
# 1. Stage 0 은 항상 이 형태로 주지만, 다르면 계산 불가로 돌림 → 이상한 배열로 엉뚱한 수치가 나오지 않음
def _is_rgb_uint8(arr: object) -> bool:
    return isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8


# ELA 를 계산할 수 있는 크기인지 확인
# 1. 짧은 변 ≥ 32 이고 긴 변 ≤ 65500 이면 True → 아니면 _compute_ela 가 재압축 전에 "계산 불가" 로 끝냄
def _ela_size_ok(h: int, w: int) -> bool:
    return min(h, w) >= ELA_MIN_SIDE and max(h, w) <= ELA_MAX_SIDE


# 원본 형식 판별 → jpeg / lossless / lossy_webp / unknown
# 1. raw_bytes 앞부분의 시그니처만 봄 (픽셀 재디코딩 없음): FFD8 → jpeg, PNG 시그니처 → lossless, RIFF…WEBP → 청크 확인
# 2. WEBP 는 청크 머리를 따라가며 VP8L(무손실)·"VP8 "(손실)을 찾음 → VP8X 확장형도 안쪽 청크로 구분. 못 찾으면 lossy_webp(점수 0 이라 안전)
# 3. 시그니처가 없으면 mime 으로 판단(image/jpg 도 jpeg 로 인정) → 그것도 모르면 unknown
def _source_kind(raw_bytes: bytes, mime: str) -> str:
    head = bytes(raw_bytes[:_RIFF_HEADER]) if raw_bytes else b""
    if head.startswith(b"\xff\xd8"):
        return KIND_JPEG
    if head.startswith(_PNG_SIGNATURE):
        return KIND_LOSSLESS
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return _webp_kind(raw_bytes)
    m = (mime or "").lower()
    if m in ("image/jpeg", "image/jpg"):
        return KIND_JPEG
    if m == "image/png":
        return KIND_LOSSLESS
    if m == "image/webp":
        return KIND_LOSSY_WEBP
    return KIND_UNKNOWN


# WEBP 청크 머리 따라가기 → lossless / lossy_webp
# 1. 청크 = 타입(4) 길이(4) 데이터(+홀수면 1바이트). 최대 64개, 파일 끝을 넘으면 멈춤 → 길이를 조작해도 예외·긴 반복 없음
# 2. 애니메이션 WEBP 는 프레임(ANMF) 청크 안에 VP8L/"VP8 " 이 있음 → ANMF 는 16바이트 프레임 머리 뒤 안쪽 청크로 들어감
#    (64개 상한은 안쪽 청크까지 합친 전체 개수)
def _webp_kind(raw: bytes) -> str:
    pos = _RIFF_HEADER
    for _ in range(_WEBP_MAX_CHUNKS):
        if pos + 8 > len(raw):
            break
        ctype = bytes(raw[pos:pos + 4])
        if ctype == b"VP8L":
            return KIND_LOSSLESS
        if ctype == b"VP8 ":
            return KIND_LOSSY_WEBP
        if ctype == b"ANMF":
            pos += 8 + _ANMF_HEADER
            continue
        (size,) = struct.unpack("<I", raw[pos + 4:pos + 8])
        pos += 8 + size + (size & 1)
    return KIND_LOSSY_WEBP


# 재압축 잔차 → (컬러 잔차 diff, 흑백 잔차 gray) 둘 다 원본 크기 uint8
# 1. 원본 → 메모리(BytesIO)에서 Pillow 로 JPEG 품질 90·4:4:4 저장(_encode_jpeg) → cv2 로 다시 읽음(_decode_jpeg)
#    → 디스크 임시 파일 없음, 입력 배열은 읽기만
# 2. diff = |원본 − 재저장| (cv2.absdiff, uint8) → 컬러는 ELA 이미지, 흑백은 통계에 씀
# 3. gray = 채널 합(uint16) // 3 → float 배열 없이 채널 평균. 재저장본은 바로 del
def _ela_residual(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    src = np.ascontiguousarray(rgb)
    buf = io.BytesIO()
    _encode_jpeg(src, buf)
    view = buf.getbuffer()
    recompressed = _decode_jpeg(view)
    del view, buf

    diff = cv2.absdiff(src, recompressed)
    del recompressed
    total = diff.sum(axis=2, dtype=np.uint16)
    total //= 3
    gray = total.astype(np.uint8)
    del total
    return diff, gray


# ELA 재압축 JPEG 저장 (Pillow, 품질 90·4:4:4)
# 1. 저장은 Pillow 로 고정 → 인코더가 바뀌면 잔차 값이 달라지니 바꾸지 말 것
def _encode_jpeg(rgb: np.ndarray, out: io.BytesIO) -> None:
    img = Image.fromarray(rgb)
    img.save(out, format="JPEG", quality=ELA_JPEG_QUALITY, subsampling=ELA_SUBSAMPLING)
    del img


# 재압축 JPEG 읽기 → (H, W, 3) RGB uint8
# 1. cv2.imdecode 로 읽음 → cv2 는 색 순서가 BGR(파랑·초록·빨강)이라 RGB 로 바꾸는데, 새 배열 없이 같은 배열 안에서 바꿈
#    → Pillow 로 다시 읽을 때 생기던 큰 복사 두 번(60MP 에서 약 400MB)이 없어짐
# 2. Pillow 로 읽은 결과와 픽셀 하나까지 똑같음 (Pillow libjpeg-turbo 3.2.0 / OpenCV 5.1.0 에서 확인)
#    → test_decode_matches_pillow 로 고정. 라이브러리 버전이 달라 이 테스트가 깨지면 피처 값이 달라진다는 뜻이니 확인할 것
# 3. EXIF 회전 정보는 무시 (우리가 방금 만든 JPEG 이라 EXIF 가 없음)
# 4. 읽기 실패는 예외 → _safe_ela 가 잡아서 중립 처리
def _decode_jpeg(data: bytes | memoryview) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError("재압축 JPEG 을 읽지 못함")
    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=bgr)
    return bgr


# ELA 이미지 저장 (화면 슬라이더용)
# 1. 잔차 × ELA_DISPLAY_GAIN(20), 255 를 넘으면 255 → 모든 사진에 같은 배율이라 밝기를 서로 비교할 수 있음
# 2. 증폭은 cv2.LUT(값 바꾸기 표: 0~255 각 값을 표의 값으로 바꿈)로 diff 를 제자리에서 바꿈
#    → 큰 배열을 하나 더 만들지 않음 (그래서 호출 뒤 diff 는 쓰면 안 됨)
# 3. orientation 이 1 이 아니면 저장 방향 잔차를 화면 방향으로 돌린 사본을 저장 → original_rgb 와 크기·방향이 같음
# 4. Pillow 로 RGB PNG 저장(compress_level=1, 큰 이미지 저장 시간 단축) → BGR 순서 실수 없음
# 5. 저장 실패는 경고 로그만 → 수치 계산은 계속됨
def _save_ela_image(diff: np.ndarray, path: Path, orientation: int = 1) -> bool:
    try:
        lut = np.clip(np.arange(256, dtype=np.int64) * ELA_DISPLAY_GAIN, 0, 255).astype(np.uint8)
        cv2.LUT(diff, lut, dst=diff)
        shown = np.ascontiguousarray(_TO_DISPLAY[orientation](diff)) if orientation != 1 else diff
        Image.fromarray(shown).save(path, format="PNG", compress_level=1)
        return True
    except Exception:
        logger.warning("ELA 이미지 저장 실패: %s", path, exc_info=True)
        return False


# 원본 크기 검은 PNG 저장 (계산 불가일 때)
# 1. 배열 앞 두 차원을 (H, W) 로 보고 검은 RGB 이미지를 만듦 → 형태를 알 수 없거나 0 크기면 저장하지 않고 경고
# 2. 화면은 원본/ELA 슬라이더라서 크기가 같아야 깨지지 않음
def _save_blank(arr: object, path: Path) -> None:
    try:
        shape = getattr(arr, "shape", None)
        if shape is None or len(shape) < 2 or shape[0] < 1 or shape[1] < 1:
            logger.warning("ELA 검은 이미지 저장 건너뜀 (입력 형태를 알 수 없음): %s", path)
            return
        h, w = int(shape[0]), int(shape[1])
        Image.new("RGB", (w, h)).save(path, format="PNG", compress_level=1)
    except Exception:
        logger.warning("ELA 검은 이미지 저장 실패: %s", path, exc_info=True)


# 흑백 잔차 통계 4개 (Stage 4 피처)
# 1. 모두 256칸 히스토그램과 행·열 합으로 계산 → float64 전체 배열을 만들지 않음
# 2. ela_mean·ela_std: 0~255 잔차의 평균·표준편차
# 3. ela_top5_concentration: 상위 5% 픽셀 좌표의 퍼짐 s = sqrt(var_x + var_y) → clip(1 − s / (대각선/√12), 0, 1)
#    - 팀 가이드 원래 공식(1 − s/대각선)은 고르게 퍼져도 약 0.71 → Stage 5 기준 0.65 를 항상 넘어서 바꿈
#    - 대각선/√12 = 이미지 전체에 고르게 퍼진 점들의 s → 고르게 퍼짐 ≈ 0, 한곳에 몰림일수록 1 에 가까움
#    - 고르는 픽셀 수 k = min(전체의 5%, 잔차가 0 아닌 픽셀 수) → 잔차 0 인 픽셀은 고르지 않음
#      (0 배경 위 2% 편집이 "고르게 퍼짐" 으로 보이던 문제 해결)
#    - 경계값과 같은 픽셀(동점, 0 제외)은 모두 같은 비율로 나눠 담음 → 합이 정확히 k, 동점 위치에 따른 치우침 없음
#      (np.argpartition(부분 정렬 함수)은 동점을 한쪽으로 몰아 골라서 평평한 이미지도 0.2 가 나옴 → 쓰지 않음)
#    - 0 아닌 픽셀이 없거나 전체의 0.1%(ELA_MIN_SIGNAL_FRACTION) 미만이면 0.0 → 점 몇 개로 -10 이 나오지 않음
# 4. ela_active_area_ratio: 평균 + 2.5·표준편차보다 큰 픽셀 비율 (표준편차 0 이면 0.0)
# 5. NaN·Inf 는 0.0, 비율은 0~1 로 자름
def _ela_stats(gray: np.ndarray) -> _ElaStats:
    n = int(gray.size)
    if gray.ndim != 2 or n == 0:  # 방어용 (정상 입력에선 안 거침: _compute_ela 가 32×32 이상 2차원만 넘김)
        return _ElaStats()
    hist = _hist256(gray)
    vals = np.arange(256, dtype=np.float64)
    mean = float((hist * vals).sum() / n)
    var = float((hist * vals * vals).sum() / n - mean * mean)
    std = math.sqrt(var) if var > 0 else 0.0

    active = 0.0
    if std > 0:
        active = float(hist[vals > mean + ELA_ACTIVE_SIGMA * std].sum() / n)

    return _ElaStats(
        mean=_finite(mean),
        std=_finite(std),
        top5_concentration=_ratio(_top_concentration(gray, hist)),
        active_area_ratio=_ratio(active),
    )


# 상위 5% 픽셀이 한곳에 몰린 정도 (설명은 _ela_stats 3번)
# 1. 0 아닌 픽셀이 0.1% 미만이면 0.0
# 2. k(고를 픽셀 수) = min(전체의 5%, 0 아닌 픽셀 수)
#    → t(경계값) = "t 이상인 픽셀이 k 개 이상" 이 되는 가장 큰 값
#    → k 가 0 아닌 픽셀 수보다 크지 않아서 t 는 항상 1 이상 → 0 픽셀은 고르지도, 동점 분배에 넣지도 않음
# 3. t 보다 큰 픽셀은 가중치 1, t 와 같은 픽셀은 (k − 큰 개수) / 같은 개수 → 가중치 합 = k
# 4. 좌표 평균·분산은 마스크(고른 픽셀 표시 배열)의 행 합(길이 H)·열 합(길이 W)으로만 계산 → 좌표 배열을 만들지 않음
def _top_concentration(gray: np.ndarray, hist: np.ndarray) -> float:
    h, w = gray.shape
    n = h * w
    nonzero = int(hist[1:].sum())
    if nonzero == 0 or nonzero < n * ELA_MIN_SIGNAL_FRACTION:
        return 0.0
    k = min(max(1, int(round(n * ELA_TOP_FRACTION))), nonzero)
    at_least = np.cumsum(hist[::-1])[::-1]  # at_least[v] = v 이상인 픽셀 수
    t = int(np.nonzero(at_least >= k)[0].max())
    above = int(at_least[t] - hist[t])
    tie_weight = (k - above) / float(hist[t])

    mask = gray > t
    rows = mask.sum(axis=1, dtype=np.float64)
    cols = mask.sum(axis=0, dtype=np.float64)
    del mask
    if tie_weight > 0:
        mask = gray == t
        rows += tie_weight * mask.sum(axis=1, dtype=np.float64)
        cols += tie_weight * mask.sum(axis=0, dtype=np.float64)
        del mask

    var_y = _weighted_var(rows)
    var_x = _weighted_var(cols)
    spread = math.sqrt(max(var_x + var_y, 0.0))
    uniform = math.hypot(h, w) / math.sqrt(12.0)
    if uniform <= 0:  # 방어용 (정상 입력에선 안 거침: 이미지가 32×32 이상이라 대각선 > 0)
        return 0.0
    return 1.0 - spread / uniform


# 위치별 가중치 → 좌표 분산
# 1. weights[i] = 좌표 i 에 있는 (가중) 픽셀 수 → Σw·i² / Σw − 평균²
def _weighted_var(weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    idx = np.arange(weights.size, dtype=np.float64)
    m = float((weights * idx).sum() / total)
    return max(float((weights * idx * idx).sum() / total - m * m), 0.0)


# 형식별 판정 → (ela_delta, ela_detail)
# 1. PNG·무손실 WEBP / 손실 WEBP → 0 + 참고 문구 (원래 JPEG 이 아니라 재압축 잔차 해석이 다름)
# 2. JPEG + concentration ≥ 0.5 + active < 0.15 → -10 + 부분 편집 의심 / 그 외 JPEG → 0 + 고르게 분포
# 3. 형식을 모르면 0 + 계산 불가 문구
def _ela_verdict(kind: str, stats: _ElaStats) -> tuple[int, str]:
    if kind == KIND_LOSSLESS:
        return 0, DETAIL_ELA_LOSSLESS
    if kind == KIND_LOSSY_WEBP:
        return 0, DETAIL_ELA_LOSSY_WEBP
    if kind != KIND_JPEG:
        return 0, DETAIL_ELA_UNAVAILABLE
    if (
        stats.top5_concentration >= ELA_LOCAL_CONCENTRATION_MIN
        and stats.active_area_ratio < ELA_LOCAL_ACTIVE_MAX
    ):
        return ELA_LOCAL_DELTA, DETAIL_ELA_LOCAL
    return 0, DETAIL_ELA_UNIFORM


# ── 공통 ────────────────────────────────────────────────

# uint8 배열의 256칸 히스토그램 (int64)
# 1. 평평하게 본 배열을 400만 개씩 나눠 np.bincount → 임시 int64 메모리가 조각 크기로 묶임
def _hist256(arr: np.ndarray) -> np.ndarray:
    flat = arr.reshape(-1)
    hist = np.zeros(256, dtype=np.int64)
    for start in range(0, flat.size, _HIST_CHUNK):
        hist += np.bincount(flat[start:start + _HIST_CHUNK], minlength=256)
    return hist


# NaN·Inf → 0.0
# 1. 숫자가 아니거나 무한대면 0.0 → Stage 4 피처에 NaN 이 들어가 점수 계산이 깨지는 것 방지
def _finite(x: float) -> float:
    x = float(x)
    return x if math.isfinite(x) else 0.0


# 비율 → 0.0~1.0
# 1. NaN·Inf 는 0.0, 범위 밖은 0 또는 1 로 자름 → concentration·active_area_ratio 가 항상 0~1
def _ratio(x: float) -> float:
    return min(max(_finite(x), 0.0), 1.0)
