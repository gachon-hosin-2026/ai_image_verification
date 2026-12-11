# ELA 의심 영역 지도 (JPEG ghost) 계산 코드 (이슈 #31)
# 1. 사진을 여러 품질(60~95)로 다시 저장해 16×16 블록마다 차이를 재고, "어떤 품질에서만 유독 차이가 작아지는 블록" 을 찾음
#    → 다른 품질로 저장됐던 조각을 붙인 곳이 그 품질에서 차이가 작아짐 (편집 위치 표시)
# 2. 화면 표시(설명) 전용. 점수·판정·Stage 4 피처에는 쓰지 않음 (사진 단위 판정 성능은 아직 검증 안 됨)
# 3. 입력은 "파일에 저장된 방향" RGB (ELA 와 같은 방식으로 되돌린 것) → JPEG 8×8 블록 격자와 맞아야 흔적이 보임
# 4. 품질별 전체 해상도 배열은 바로 버리고 블록 평균만 남김 → 12MP 에서 블록 배열 전체 약 3MB (float64, 품질 8개)
# 5. stage2_forensics 를 import 하지 않음 → 순환 import 없음 (stage2 가 이 파일을 부르기만 함)
# 6. 실측 (Windows): 12MP 약 1.3초·추가 약 100MB / 60MP 10.4초(방향 1)~12.7초(방향 6)·추가 약 0.40GB
#    → 화면 표시 전용인데 Stage 2 시간을 2배 넘게 늘려서 24MP 초과는 건너뜀 (GHOST_MAX_PIXELS)
# 7. DQ(이중 압축 흔적) 점수와 합치는 combine_dq·combined_alpha·GHOST_DQ_* 기준도 여기 둠 (이슈 #54, DQ 계산은 ela_dq.py)
#    → 결합 여부는 stage2 _ghost_alpha_with_dq 가 정함
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

# 다시 저장할 품질 목록
# 1. 60~95, 5 간격 8개 → 품질마다 JPEG 저장·읽기 1번씩이라 시간이 개수에 비례
# 2. 바꾸면 점수 분포(z)가 달라짐 → GHOST_Z_* 표시 기준을 다시 확인할 것
GHOST_QUALITIES = (60, 65, 70, 75, 80, 85, 90, 95)

# 블록·크기 설정
# 1. GHOST_BLOCK: 16×16 블록 평균으로 차이를 잼 → JPEG 8×8 격자 2칸 단위라 격자와 어긋나지 않음
# 2. GHOST_MIN_SIDE: 짧은 변 < 64 면 블록이 4줄도 안 돼 중앙값·MAD 가 의미 없음 → None (계산 안 함)
# 3. GHOST_MAX_SIDE: 긴 변 > 65500 이면 Pillow JPEG 저장 한계 → None (ELA_MAX_SIDE 와 같은 기준)
# 4. GHOST_MAX_PIXELS: 가로×세로 > 24,000,000(24MP) 이면 ghost 만 건너뜀 → None (ELA·FFT 는 그대로 계산)
#    → 60MP 실측 10.4~12.7초·추가 0.40GB 라 표시용으로는 너무 무거움. 보통 폰 사진(12MP)·고화소 모드 일부(24MP 이하)는 계산
GHOST_BLOCK = 16
GHOST_MIN_SIDE = 64
GHOST_MAX_SIDE = 65500
GHOST_MAX_PIXELS = 24_000_000

# 평평한 블록·단색 판정
# 1. GHOST_FLAT_MSE: 블록의 품질 8개 평균 차이(픽셀당 제곱 오차)가 이보다 작으면 평평한 블록 → 0점
#    → 하늘·벽처럼 거의 안 변하는 블록은 작은 잡음끼리 나눠서 값이 튀므로 제외
# 2. GHOST_FLAT_PTP: 밝기 최대-최소가 이보다 작으면 단색 사진 → None
GHOST_FLAT_MSE = 0.5
GHOST_FLAT_PTP = 1

# 의심 점수 정규화
# 1. 블록별로 품질 8개 차이의 평균으로 나눔 (N = d / mean_q d) → 질감이 많은 블록·적은 블록을 같은 눈금으로 비교
#    (저장소 밖 측정: 평균 나누기 픽셀 AUC 0.80~0.83 / 최소~최대 0.63~0.68)
# 2. 품질마다 블록들의 중앙값·MAD(중앙값 절대 편차)로 z = (중앙값 − N) / (1.4826·MAD) → 다른 블록보다 유독 작으면 양수
# 3. 블록 점수 = 품질들 중 가장 큰 z, 0 ~ GHOST_Z_MAX 로 자름 → NaN·Inf 없음
# 4. GHOST_MAD_MIN: 품질별 MAD 가 0.001 보다 작으면 그 품질은 z=0 (계산에서 뺌)
#    → 같은 무늬가 반복돼 블록 절반 이상의 곡선이 똑같으면 MAD=0 → 분모가 GHOST_EPS 만 남아 반복 아닌 곳이 전부 z=10 이 됐음
#      (검토 실측: 반복 무늬 62.5% + 텍스처 37.5% 사진에서 텍스처 100% 칠해짐)
#    → 편집 없는 사진 47장 실측 MAD 최소 0.0016 이라 보통 사진 결과는 그대로
GHOST_MAD_SCALE = 1.4826
GHOST_MAD_MIN = 0.001
GHOST_EPS = 1e-6
GHOST_Z_MAX = 10.0

# 화면 표시 기준
# 1. z ≥ 3 인 블록 중 8방향(상하좌우·대각선)으로 이어진 덩어리가 8블록 이상인 것만 칠함, 나머지는 투명(원본 그대로)
#    → 혼자 튀는 블록(점)은 지우고 "영역" 만 남김 (저장소 밖 측정, 폰·줌 사진)
#      편집 영역 색칠 4.9% → 7.8% / 편집 없는 사진 칠해진 비율 0.53% → 0.27% (z≥4 하나씩 칠하던 방식 대비)
#    → 3×3 중앙값으로 매끄럽게 하는 방식은 신호가 0.1% 로 사라져서 안 씀
# 2. 칠하는 블록은 불투명도 0.35 에서 시작해 z 가 8 이상이면 0.6 (사이는 직선)
#    → 예전 방식(z 4~8 을 0~0.6)은 실제 편집 블록 대부분이 z 4~5 라 0.15 안팎으로 거의 안 보였음
#    → 최대 0.6 이라 칠한 곳도 원본이 비쳐 보임
# 3. 색은 빨강 계열 한 가지 → "색이 진한 곳 = 의심" 으로 읽힘
# 4. 표시용이라 수치·판정에는 영향 없음
GHOST_Z_LOW = 3.0
GHOST_Z_HIGH = 8.0
GHOST_MIN_REGION = 8
GHOST_ALPHA_MIN = 0.35
GHOST_ALPHA_MAX = 0.6
GHOST_COLOR = (255, 32, 32)

# DQ(이중 압축 흔적, ela_dq.py) 결합 시 화면 표시 기준 (이슈 #54)
# 1. 결합 점수 = (ghost z + DQ z) / 2 (combine_dq) → z ≥ 4 인 블록 중 8방향 덩어리 12블록 이상만 칠함 (12 는 5번)
#    → 아래 1·2번 측정은 덩어리 8 때 값. 저장소 밖 측정(평균 결합): z≥4·8블록 = 편집 칠함 25%·정밀도 76%·편집 없는 사진 0.32%
#      / z≥3·16블록 = 30.5%·72%·0.41% → 덜 칠하되 칠한 곳이 맞는 쪽을 고름 (표시 전용·단정하지 않는 화면이라)
#    → DQ 근거 부족 칸 보류(ela_dq.DQ_MIN_NONZERO)를 넣은 뒤 같은 측정: 23.4%·79.2%·0.23%
#      (편집 없는 사진 69장 중 칠해진 사진 4장, 예전 ghost 만 쓰던 규칙은 11장)
# 2. DQ 가 판단 보류한 칸(ela_dq.DQ_MIN_NONZERO)은 결합하지 않고 ghost 기준(z ≥ GHOST_Z_LOW)으로만 판단 (combined_alpha)
#    → 덩어리(GHOST_DQ_MIN_REGION)는 보류 칸·결합 칸을 합쳐서 셈
#    → 저장소 밖 측정 (보류 칸 처리 3가지, 같은 사진): 보류 칸을 평균에 0 으로 넣기(예전) 23.4%·79.2%·0.23%·칠해진 사진 4장
#      / 보류 칸은 ghost z 를 결합 점수로 쓰기(4 기준) 23.4%·79.1% / 거기에 보류 > 50% 면 ghost 만 = 같음
#      / 보류 칸 ghost ≥ 3 (지금) 23.5%·80.8%·0.23%·4장, 폰 원본 8장 0% → 하나만 정밀도·칠함이 함께 올라 채택
# 3. DQ 가 없을 때(표본 부족·계산 대상 아님·크기 다름·실패)는 위의 GHOST_Z_LOW·GHOST_MIN_REGION 그대로
#    → 단, DQ 흔적 없음(ela_dq.DQ_NO_TRACE)은 칠하지 않음 (6번) → 그림도 만들지 않음 (ghost 점수도 계산 안 함, 이슈 #79)
# 4. 불투명도는 칸마다 자기 기준 → GHOST_Z_HIGH 일 때 GHOST_ALPHA_MIN → GHOST_ALPHA_MAX (직선)
#    → 결합 칸은 GHOST_DQ_Z_LOW(4) 부터, 보류 칸은 GHOST_Z_LOW(3) 부터
# 5. 결합 덩어리 8 → 12 블록 (이슈 #70) → 작은 덩어리(8~11 블록, 약 2,000~2,800 픽셀)는 더 이상 칠하지 않음
#    → 저장소 밖 측정 (기존 세트 편집 159·깨끗한 69 / 새 합성 세트 편집 186·깨끗한 156, 편집 칠함·정밀도·칠해진 깨끗한 사진)
#      덩어리 8 : 기존 23.5%·80.8%·4/69 / 새 33.4%·74.6%·19/156
#      덩어리 12: 기존 22.8%·82.4%·3/69 / 새 32.6%·80.3%·13/156, 폰 원본 8장 0% 그대로
#    → 단, 한 번만 압축된 폰 원본(DQ None → ghost 만 쓰는 3·8 경로)은 공개 폰 원본 22장 중 18장을 칠함 (6번에서 고침)
#    → 새 합성 = 격자가 어긋난 조각·폰 원본(q≈96) 위 편집·웹 q75 조각·PNG 조각·카톡 재압축
#      (카톡 재압축은 편집 칠함 판단에서 빼고 깨끗한 사진만 셈)
#    → host 를 두 묶음으로 나눠도 두 묶음 모두 덩어리 8 보다 나빠지지 않음
#    → 깨끗한 사진 오탐은 대부분 ghost 는 낮은데 DQ z 만 튄 칸이었음 (이미 JPEG 인 사진을 q85·90 으로 다시 저장한 경우)
#    → 같이 시험했지만 쓰지 않은 방식 (모두 정밀도·오탐 기준 미달)
#      DQ 점수를 계수 수로 나눔(÷c, ÷√c): 기존 정밀도 72~78%, 칠해진 깨끗한 7~8/69
#      DQ 를 32·48 픽셀 창으로도 계산: 정밀도 53~78%, 칠해진 깨끗한 9~21/69
#      어긋난 8×8 격자 보조 지도: 새 세트 편집 칠함은 올랐지만 기존 정밀도 54~79%, 격자 기준이 낮으면 폰 원본도 칠해짐
#      ghost z ≥ 1·2 일 때만 결합 칸 칠함: 칠해진 깨끗한 사진이 덩어리 12 보다 줄지 않거나(16 = 16), 편집 칠함이 1%p 넘게 줄어듦
# 6. DQ 흔적 없음(ela_dq.DQ_NO_TRACE)이면 칠하지 않음 (이슈 #73, stage2 _safe_ghost)
#    → 그림도 만들지 않고 ghost 점수도 계산하지 않음 (이슈 #79, 칠할 곳이 없으면 이유와 상관없이 그림 없음)
#    → 표본은 충분한데 이중 압축 무늬가 없음 = 대개 고품질(q95 안팎 이상)로 한 번만 저장한 사진
#      → 다시 저장한 적이 없어 압축 흔적 차이로 찾을 편집이 없음
#      → 반대는 아님: 한 번만 저장해도 q92 이하면 무늬가 잡혀 결합 경로로 감 (합성 실측 q50~92 ok, q95~100 흔적 없음)
#      ghost 단독 기준(3·8)은 이런 사진의 질감 차이를 칠했음 (공개 폰 원본 22장 중 19장이 흔적 없음, 그중 18장 칠함)
#    → 흔적 없음 = 표본은 충분한데 무늬가 없음 (ela_dq.DQ_NO_TRACE). 표본 부족(DQ_SPARSE)·계산 대상 아님·실패·크기 다름은 예전처럼 ghost 만 3·8
#    → 저장소 밖 측정 (결합 경로는 모든 후보가 지금 규칙, 미리 정한 조건 = host 두 묶음 모두 편집 칠함 손해 ≤ 1%p·정밀도·칠해진 깨끗한 수 안 나빠짐·폰 원본 0/8)
#      기존 22.8%·82.4%·3/69 / 새 32.6%·80.3%·13/156 / 폰 원본 0/8 → 모든 후보 같음 (두 묶음 차이 0)
#      → 기존·새 벤치에는 흔적 없음 경로 사진이 없어(기존 56장은 표본 부족) 후보 구분이 안 됨
#    → 고른 근거: 공개 폰 기준용 11장 원본 칠해진 사진 11 → 1 (남은 1장은 결합 경로)
#      / 실제 사진 조각 합성의 흔적 없음 경로에서 지금 규칙 정밀도가 낮음: g(압축 흔적 지운 바탕·원래 바탕 + 예전 JPEG 조각, 한 번 저장) 285장 4.9%
#        (조각 크기별 최대 12.5%), f(폰 원본 디코드 + q75 조각, q95 저장) 30장 4.1%
#    → 버린 후보: ghost 단독 4·12 (기준용 7/11 칠함, g 정밀도 4.8%) / ghost 단독 3·12·품질 60~85 z 만 3·8 (11/11 칠함)
#      / 넓은 정의(흔적 못 찾음 전부 안 칠함) → 표본 부족인 작은 사진(기존 세트 56장)까지 꺼짐
#    → 한계: 합성 텍스처(테스트)와 달리 실제 사진에 조각을 붙이고 한 번 저장한 편집은 이 지도로 위치를 찾기 어려움
#      → 결합 경로로 간 g 243장도 편집 칠함 1.4%·정밀도 9.6%
#    → 최종 확인 (튜닝 전, 공개 폰 확인용 11장, 결과 보고 기준 바꾸지 않음)
#      원본 칠해진 사진 8 → 0 (흔적 없음 9장·결합 2장) / q85 재저장 4 → 4 (모두 결합 경로, 그대로) / q90 재저장 1 → 0
#      같은 방식 g 528장: 흔적 없음 경로 276장 지금 규칙 편집 칠함 9.8%·정밀도 12.8% → 칠하지 않음 / 결합 경로 252장 1.9%·28.7% 그대로
GHOST_DQ_Z_LOW = 4.0
GHOST_DQ_MIN_REGION = 12

# 섞기 조각 크기
# 1. 512행씩 나눠 원본과 색을 섞음 → uint16 임시 배열이 조각 크기로 묶여 큰 사진도 메모리가 적게 듦
_BLEND_ROWS = 512


# 의심 점수 지도 계산 (진입점)
# 1. 입력: 저장 방향 RGB (H, W, 3) uint8, is_jpeg(원본이 JPEG 인지)
# 2. 출력: (H//16, W//16) float32, 0~GHOST_Z_MAX → 클수록 "다른 부분과 저장 흔적이 다름"
#    → 16 배수가 안 되는 오른쪽·아래 가장자리는 지도에 없음 (ghost_alpha 가 투명으로 채움)
# 3. None: JPEG 아님(PNG·WebP 는 이전 JPEG 저장 흔적이 없어 의미 없음) / 형태 이상 / 짧은 변 < 64 / 긴 변 > 65500
#    / 24MP 초과(too_large) / 단색
# 4. 실패는 예외 → 부르는 쪽(stage2 _safe_ghost)이 잡아서 경고 로그 + 이미지 없음
# 5. ghost_gray(검사 + 밝기) → ghost_map_from_gray(점수) 를 이어 부름 (이슈 #79)
#    → stage2 는 두 조각 사이에서 DQ 상태를 먼저 보고, 흔적 없음이면 점수 계산을 건너뜀
def ghost_map(stored_rgb: np.ndarray, is_jpeg: bool) -> np.ndarray | None:
    gray = ghost_gray(stored_rgb, is_jpeg)
    if gray is None:
        return None
    return ghost_map_from_gray(gray)


# 의심 점수를 계산할 밝기 배열 (ghost_map 앞 조각) → (bh·16, bw·16) uint8 또는 None
# 1. None 인 경우 = ghost_map 이 None 인 경우 전부 (3번: JPEG 아님·형태 이상·작음·너무 큼·24MP 초과·단색)
#    → stage2 는 이게 None 이면 DQ 도 계산하지 않음 (예전에 ghost 점수가 None 이면 DQ 를 안 부르던 것과 같은 사진들)
# 2. 16 배수가 안 되는 오른쪽·아래 가장자리는 잘라냄
def ghost_gray(stored_rgb: np.ndarray, is_jpeg: bool) -> np.ndarray | None:
    if not is_jpeg or not _is_rgb_uint8(stored_rgb):
        return None
    h, w = stored_rgb.shape[:2]
    if min(h, w) < GHOST_MIN_SIDE or max(h, w) > GHOST_MAX_SIDE or too_large(h, w):
        return None

    bh, bw = h // GHOST_BLOCK, w // GHOST_BLOCK
    gray = cv2.cvtColor(np.ascontiguousarray(stored_rgb), cv2.COLOR_RGB2GRAY)
    gray = np.ascontiguousarray(gray[: bh * GHOST_BLOCK, : bw * GHOST_BLOCK])
    if int(gray.max()) - int(gray.min()) < GHOST_FLAT_PTP:
        return None
    return gray


# 밝기 배열 → 의심 점수 지도 (ghost_map 뒤 조각) → (bh, bw) float32, 0~GHOST_Z_MAX
# 1. 입력은 ghost_gray 가 돌려준 배열 (16 배수 크기) → 품질마다 다시 저장한 차이로 점수 (비싼 부분)
def ghost_map_from_gray(gray: np.ndarray) -> np.ndarray:
    bh, bw = gray.shape[0] // GHOST_BLOCK, gray.shape[1] // GHOST_BLOCK
    diffs = np.stack([_block_mse(gray, q, bh, bw) for q in GHOST_QUALITIES])
    return _ghost_score(diffs)


# 사진이 ghost 를 건너뛸 만큼 큰지 (가로×세로 > GHOST_MAX_PIXELS)
# 1. stage2 _safe_ghost 가 방향을 돌린 사본을 만들기 전에 먼저 불러 info 로그를 남김 → 큰 사진에서 사본 메모리도 안 씀
# 2. ghost_map 도 같은 검사를 함 → 직접 불러도 큰 사진은 None
def too_large(h: int, w: int) -> bool:
    return int(h) * int(w) > GHOST_MAX_PIXELS


# 입력이 (H, W, 3) uint8 인지 확인
# 1. stage2 의 _is_rgb_uint8 과 같은 기준 (순환 import 를 피하려고 따로 둠)
def _is_rgb_uint8(arr: object) -> bool:
    return isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8


# 품질 q 로 다시 저장했을 때 블록별 평균 제곱 차이 → (bh, bw) float64
# 1. 밝기 한 채널을 Pillow 로 메모리에서 JPEG 저장 → cv2 로 읽음 (디스크 임시 파일 없음)
#    → 밝기만 쓰는 이유: RGB 보다 정확하고 빠름 (저장소 밖 측정, 12MP 0.65초)
# 2. absdiff(uint8) → 제곱(uint16, 최대 65025 라 넘치지 않음) → 16×16 블록 합 ÷ 256
# 3. 전체 해상도 배열(재저장본·차이)은 함수 안에서 끝남 → 블록 평균만 돌려줌
def _block_mse(gray: np.ndarray, quality: int, bh: int, bw: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, format="JPEG", quality=quality)
    view = buf.getbuffer()
    dec = cv2.imdecode(np.frombuffer(view, np.uint8), cv2.IMREAD_GRAYSCALE)
    del view, buf
    if dec is None or dec.shape != gray.shape:
        raise ValueError(f"ghost 재저장 JPEG(q{quality})을 읽지 못함")

    sq = cv2.absdiff(gray, dec).astype(np.uint16)
    del dec
    sq *= sq
    sums = sq.reshape(bh, GHOST_BLOCK, bw, GHOST_BLOCK).sum(axis=(1, 3), dtype=np.float64)
    del sq
    return sums / float(GHOST_BLOCK * GHOST_BLOCK)


# 블록별 차이 (품질 수, bh, bw) → 의심 점수 (bh, bw) float32
# 1. 평평한 블록(평균 차이 < GHOST_FLAT_MSE)은 NaN 으로 빼고 계산 → 마지막에 0점
# 2. 품질마다 남은 블록의 중앙값·MAD 로 z (설명은 GHOST_MAD_SCALE 묶음 주석)
#    → 남은 블록이 없으면 전부 0점
#    → MAD < GHOST_MAD_MIN 인 품질은 z=0 (반복 무늬에서 분모가 0 에 가까워 전부 튀는 것 방지)
# 3. NaN·Inf 는 0, 0~GHOST_Z_MAX 로 자름
def _ghost_score(diffs: np.ndarray) -> np.ndarray:
    mean = diffs.mean(axis=0)
    usable = mean >= GHOST_FLAT_MSE
    out = np.zeros(mean.shape, dtype=np.float32)
    if not usable.any():
        return out

    norm = diffs[:, usable] / mean[usable]          # (품질 수, 쓸 수 있는 블록 수)
    med = np.median(norm, axis=1, keepdims=True)
    mad = np.median(np.abs(norm - med), axis=1, keepdims=True)
    z = (med - norm) / (GHOST_MAD_SCALE * mad + GHOST_EPS)
    z = np.where(mad >= GHOST_MAD_MIN, z, 0.0)  # mad 는 (품질 수, 1) → 품질 줄 단위로 뺌
    score = np.nan_to_num(z.max(axis=0), nan=0.0, posinf=GHOST_Z_MAX, neginf=0.0)
    out[usable] = np.clip(score, 0.0, GHOST_Z_MAX)
    return out


# ghost 점수와 DQ 점수 결합 → (bh, bw) float32 = 두 z 의 평균 (이슈 #54)
# 1. 둘 다 저장 방향 16×16 격자 (h//16, w//16) 라 같은 칸끼리 평균 → 한쪽만 튀는 블록은 절반으로 줄어 덜 칠해짐
# 2. 크기가 다르면 ValueError (부르는 쪽 stage2 는 크기가 같을 때만 부름)
# 3. NaN·Inf 는 0 / GHOST_Z_MAX 로 바꾼 뒤 평균 → 결과도 0~GHOST_Z_MAX
def combine_dq(ghost_z: np.ndarray, dq_z: np.ndarray) -> np.ndarray:
    if ghost_z.shape != dq_z.shape:
        raise ValueError(f"ghost 점수 {ghost_z.shape} 와 DQ 점수 {dq_z.shape} 크기가 다름")
    g = np.nan_to_num(ghost_z.astype(np.float32), nan=0.0, posinf=GHOST_Z_MAX, neginf=0.0)
    d = np.nan_to_num(dq_z.astype(np.float32), nan=0.0, posinf=GHOST_Z_MAX, neginf=0.0)
    return np.clip((g + d) * 0.5, 0.0, GHOST_Z_MAX).astype(np.float32)


# 의심 점수 지도 → 픽셀 불투명도 (H, W) uint8 (0~255)
# 1. 칠할 블록 = z ≥ z_low 이고 8방향 연결 덩어리 크기 ≥ min_region (_paint_mask)
#    → 기본값(GHOST_Z_LOW·GHOST_MIN_REGION) = ghost 만 쓸 때 규칙. DQ 결합 때는 GHOST_DQ_* 를 넘김
# 2. 칠할 블록 불투명도 = GHOST_ALPHA_MIN ~ GHOST_ALPHA_MAX (z 가 z_low → GHOST_Z_HIGH 일 때 직선), 나머지 0(투명)
# 3. 블록 한 칸을 16×16 픽셀로 그대로 키움(nearest) → 블록 경계가 보여 "어느 블록" 인지 알 수 있음
# 4. 16 배수 밖 오른쪽·아래 가장자리는 0 → 크기는 항상 (h, w) = 점수를 계산한 배열과 같은 방향·크기
# 5. 덩어리는 점수 지도 방향과 상관없음 (8방향 연결은 회전·뒤집기해도 같음) → 저장 방향에서 계산해 돌려도 결과가 같음
def ghost_alpha(
    score: np.ndarray,
    h: int,
    w: int,
    z_low: float = GHOST_Z_LOW,
    min_region: int = GHOST_MIN_REGION,
) -> np.ndarray:
    z = _clean_z(score)
    return _blocks_to_alpha(z, z_low, _paint_mask(z, z_low, min_region), h, w)


# DQ 결합 불투명도 (H, W) uint8 (0~255) — 칸마다 기준이 다름 (이슈 #54)
# 1. 판단 보류 칸(hold True)은 ghost z 그대로, 기준 GHOST_Z_LOW / 나머지 칸은 combine_dq 평균, 기준 GHOST_DQ_Z_LOW
#    → 보류 칸을 평균에 0 으로 넣으면 ghost z 가 절반이 돼 그 칸이 거의 안 칠해졌음 (설명은 GHOST_DQ_* 묶음 주석)
# 2. 기준을 넘은 칸을 종류 상관없이 8방향 덩어리로 묶어 GHOST_DQ_MIN_REGION 이상만 칠함
# 3. 불투명도·키우기·가장자리 처리는 ghost_alpha 와 같음 (_blocks_to_alpha)
# 4. 세 지도 크기가 다르면 ValueError (부르는 쪽 stage2 는 크기가 같을 때만 부름)
def combined_alpha(ghost_z: np.ndarray, dq_z: np.ndarray, hold: np.ndarray, h: int, w: int) -> np.ndarray:
    if hold.shape != ghost_z.shape:
        raise ValueError(f"보류 표시 크기 {hold.shape} 가 ghost 지도 {ghost_z.shape} 와 다름")
    hold = hold.astype(bool)
    z = np.where(hold, _clean_z(ghost_z), combine_dq(ghost_z, dq_z)).astype(np.float32)
    z_low = np.where(hold, np.float32(GHOST_Z_LOW), np.float32(GHOST_DQ_Z_LOW)).astype(np.float32)
    return _blocks_to_alpha(z, z_low, _region_mask(z >= z_low, GHOST_DQ_MIN_REGION), h, w)


# 점수 지도 NaN·Inf 정리 → float32 (NaN·-Inf = 0, +Inf = GHOST_Z_MAX)
def _clean_z(score: np.ndarray) -> np.ndarray:
    return np.nan_to_num(score.astype(np.float32), nan=0.0, posinf=GHOST_Z_MAX, neginf=0.0)


# 칠할 블록 표시 + 점수 → 픽셀 불투명도 (H, W) uint8
# 1. 불투명도 = GHOST_ALPHA_MIN + (MAX − MIN) × (z − z_low) / (GHOST_Z_HIGH − z_low), 0~1 로 자름
#    → z_low 는 숫자 하나 또는 칸마다 다른 배열 (combined_alpha)
# 2. 칠하지 않는 블록은 0. 블록 → 16×16 픽셀(nearest), 16 배수 밖 가장자리는 0
# 3. 계산은 float32 (z_low 도 float32 로 바꿈) → 숫자 기준일 때 예전 ghost_alpha 와 픽셀까지 같음
def _blocks_to_alpha(z: np.ndarray, z_low: float | np.ndarray, paint: np.ndarray, h: int, w: int) -> np.ndarray:
    z_low = np.asarray(z_low, dtype=np.float32)
    span = np.maximum(np.float32(GHOST_Z_HIGH) - z_low, np.float32(1e-6))
    level = GHOST_ALPHA_MIN + (GHOST_ALPHA_MAX - GHOST_ALPHA_MIN) * np.clip((z - z_low) / span, 0.0, 1.0)
    blocks = np.where(paint, np.rint(level * 255.0), 0).astype(np.uint8)

    alpha = np.zeros((h, w), dtype=np.uint8)
    bh, bw = blocks.shape
    if bh and bw:
        big = np.repeat(np.repeat(blocks, GHOST_BLOCK, axis=0), GHOST_BLOCK, axis=1)
        ch, cw = min(h, big.shape[0]), min(w, big.shape[1])
        alpha[:ch, :cw] = big[:ch, :cw]
    return alpha


# 칠할 블록 표시 (bh, bw) bool
# 1. z ≥ z_low 인 블록을 cv2.connectedComponentsWithStats(8방향 연결)로 덩어리로 묶음
# 2. 덩어리 블록 수(CC_STAT_AREA) ≥ min_region 인 덩어리만 True → 혼자 튀는 블록·작은 점은 안 칠함
#    → 기본값은 ghost 만 쓸 때 기준(GHOST_Z_LOW·GHOST_MIN_REGION), DQ 결합 때는 GHOST_DQ_* 를 넘김
# 3. 빈 지도·1줄 지도도 예외 없이 처리 (cv2 는 2차원 uint8 만 받아서 크기 0 이면 바로 전부 False)
def _paint_mask(z: np.ndarray, z_low: float = GHOST_Z_LOW, min_region: int = GHOST_MIN_REGION) -> np.ndarray:
    return _region_mask(z >= z_low, min_region)


# 기준을 넘은 칸 (bh, bw) bool → 8방향 덩어리 크기 ≥ min_region 인 칸만 True
# 1. _paint_mask(숫자 기준)·combined_alpha(칸마다 기준) 가 같이 씀
def _region_mask(over: np.ndarray, min_region: int) -> np.ndarray:
    hot = over.astype(np.uint8)
    if hot.size == 0 or not hot.any():
        return hot.astype(bool)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_region
    keep[0] = False  # 0번 라벨 = 배경 (z < z_low)
    return keep[labels]


# 원본 위에 의심 색 덮기 → (H, W, 3) uint8 RGB (불투명)
# 1. out = (원본 × (255 − a) + 색 × a) / 255 → a=0 인 곳은 원본 픽셀 그대로
# 2. 512행씩 uint16 으로 계산 (255×255 = 65025 라 넘치지 않음) → float 전체 배열 없음
# 3. 투명 PNG 가 아니라 원본을 구워 넣는 이유: 화면 슬라이더는 오른쪽에 이 그림만 보여서 투명하면 검은 배경이 비침
def blend_overlay(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    if rgb.shape[:2] != alpha.shape:
        raise ValueError(f"원본 {rgb.shape[:2]} 과 불투명도 {alpha.shape} 크기가 다름")
    color = np.array(GHOST_COLOR, dtype=np.uint16)
    out = np.empty_like(rgb)
    for r0 in range(0, rgb.shape[0], _BLEND_ROWS):
        a = alpha[r0:r0 + _BLEND_ROWS, :, None].astype(np.uint16)
        mixed = rgb[r0:r0 + _BLEND_ROWS].astype(np.uint16) * (255 - a) + color * a
        mixed += 127
        mixed //= 255
        out[r0:r0 + _BLEND_ROWS] = mixed
    return out
