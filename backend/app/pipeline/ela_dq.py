# DCT 이중 압축 흔적(DQ) 지도 계산 코드 (이슈 #54)
# 1. JPEG 파일의 밝기(Y) 양자화 표 q2 와 8×8 블록 DCT 계수로, 주파수마다 "첫 저장 때 양자화 값 q1" 을 추정
#    → 두 번 양자화된 계수는 히스토그램에 주기 무늬 n(k) 가 생김 (Bianchi & Piva 2012, 같은 격자 경우의 단순화)
# 2. 블록마다 그 무늬에 맞는 정도(로그 합)를 재서, 다른 블록보다 유독 안 맞는 블록 = 저장 흔적이 다른 곳 → z 가 큼
# 3. 화면 표시(의심 영역 지도) 전용. 점수·판정·Stage 4 피처에는 쓰지 않음
#    → 휴대폰 원본도 기기 안에서 다시 압축돼 흔적이 잡히는 경우가 있어, 흔적만으로 편집 여부를 단정하지 않음
# 4. 입력은 원본 파일 바이트 그대로 (EXIF 회전 안 함) → 결과는 "파일에 저장된 방향" 16×16 격자 = ela_ghost 점수와 같은 격자
# 5. stage2_forensics 를 import 하지 않음 → 순환 import 없음 (stage2 가 이 파일을 부르기만 함)
from __future__ import annotations

import io
import logging

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# 쓰는 주파수 (8×8 DCT 안의 (행, 열))
# 1. 지그재그 순서 1~15 = 저주파 AC 15개 → 값이 커서 양자화 무늬가 잘 보이고, 고주파는 거의 0 이라 정보가 없음
# 2. DC(0, 0)는 밝기 평균이라 사진마다 분포가 제각각 → 제외
DQ_ZIGZAG = (
    (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1),
    (3, 0), (4, 0), (3, 1), (2, 2), (1, 3), (0, 4), (0, 5),
)
DQ_N_FREQ = len(DQ_ZIGZAG)

# 첫 양자화 값(q1) 추정 설정
# 1. DQ_Q1_MAX: q1 후보 1..40 (q2 와 같은 값은 무늬가 없어 제외) → 보통 JPEG 품질 범위의 저주파 양자화 값을 덮음
# 2. DQ_K_MAX: 양자화된 계수 k 는 |k| ≤ 80 만 셈 → 범위 밖은 ±81 표시 칸에 모은 뒤 히스토그램·블록 점수에서 0 으로 처리
#    (±80 칸에 섞지 않음 → 폰 원본처럼 q2 가 작은 사진에서 끝 칸이 부풀지 않음)
# 3. DQ_MIX: 우도 = 0.8·n(k) + 0.2 → n(k)=0 인 칸에 계수가 조금 있어도 log 가 −∞ 로 가지 않음
# 4. DQ_GAIN_MIN: 계수 하나당 평균 로그 우도(무늬 없음 대비 이득)가 0.01 미만이면 그 주파수는 안 씀
# 5. DQ_MIN_COEFS: 그 주파수의 0 아닌 계수가 200 개 미만이면 표본 부족 → 안 씀
# 6. DQ_MIN_FREQ: 쓴 주파수가 2 개 미만이면 "흔적을 찾지 못함" → None (지도 없음)
#    → 흔적 없음·표본 부족을 나누는 기준(표본 충분 주파수 수 ≥ DQ_MIN_FREQ)으로도 씀 (dq_map_status)
DQ_Q1_MAX = 40
DQ_K_MAX = 80
DQ_MIX = 0.8
DQ_GAIN_MIN = 0.01
DQ_MIN_COEFS = 200
DQ_MIN_FREQ = 2

# 블록 점수·정규화 설정
# 1. 블록 점수 = 쓴 주파수의 log(clip(n(k), 0.05, 8)) 합 (k=0 은 0) → 무늬와 안 맞을수록 작아짐
#    → 0.05~8 로 자르는 이유: n(k)=0 인 칸 하나가 블록 점수를 −∞ 로 만들지 않게
# 2. 8×8 블록 점수를 2×2 로 합쳐 16×16 격자 → ela_ghost 점수와 같은 크기 (h//16, w//16)
# 3. z = (중앙값 − S) / (1.4826·MAD) → 다른 블록보다 유독 작으면 양수, 0~10 으로 자름
#    → MAD < 0.001 이면(거의 모든 블록이 같은 점수) 전부 0
DQ_L_MIN = 0.05
DQ_L_MAX = 8.0
DQ_MAD_SCALE = 1.4826
DQ_MAD_MIN = 1e-3
DQ_Z_MAX = 10.0

# 근거 부족 칸 판단 보류 (이슈 #54)
# 1. 16×16 칸마다 쓴 주파수에서 0 아닌 k(범위 안) 개수를 셈 → DQ_MIN_NONZERO(4) 미만이면 그 칸은 판단 보류
#    → 보류 칸은 중앙값·MAD 계산에서 빼고 z = 0 / 모든 칸이 보류면 지도 전체가 0 (None 아님)
#    → 보류 표시는 dq_map 이 z 와 함께 돌려줌 → stage2 결합에서 보류 칸은 ghost 기준으로만 판단 (ela_ghost.combined_alpha)
# 2. 이유: 배경이 흐린 사진은 칸 대부분이 계수 0 개라 S = 0 이 중앙값·MAD 를 차지함
#    → 질감이 있는 칸이 전부 "유독 작은 S" 로 z 가 크게 나왔음 (저장소 밖 측정: 편집 없는 Lightroom 사진 5.89% 칠함 → 0%)
# 3. 저장소 밖 측정 (결합 z≥4·8 기준): 칠해진 깨끗한 사진 5/69 → 4/69, 편집 칠함 25.3% → 23.4%,
#    p96·web75 그대로, 폰 사진 0% 그대로
#    → c = 8 은 칠해진 깨끗한 사진 수가 줄지 않았고, c = 16 은 편집 칠함·web75·폰 사진 조건을 못 지켜서 안 씀
DQ_MIN_NONZERO = 4

# 크기 설정
# 1. 짧은 변 < 64 → None (ela_ghost 의 GHOST_MIN_SIDE 와 같은 기준, 16×16 블록이 4줄도 안 됨)
DQ_MIN_SIDE = 64

# 계산 조각 크기
# 1. 8×8 블록 64 줄(512 픽셀 행)씩 DCT → 조각마다 float32 임시 배열이 (64 × 블록 열 수 × 64) 로 묶임
#    → 12MP(블록 열 500) 조각당 약 8MB × 몇 개. 전체 DCT 배열(12MP 48MB)을 만들지 않음
# 2. 조각 밖에 남기는 것은 15 개 주파수의 k (int16) 뿐 → 12MP 약 5.6MB
_DQ_ROW_CHUNK = 64

# 범위 밖 k 표시값과 표 크기
# 1. k 를 ±(DQ_K_MAX + 1) 로 잘라 저장 → ±81 은 "범위 밖" 표시 (히스토그램·점수 표에서 0)
# 2. 표 길이 163 = −81..81, 가운데(162/2)가 k=0
_K_OUT = DQ_K_MAX + 1
_LUT_LEN = 2 * _K_OUT + 1


# 정규직교 8×8 DCT-II 행렬 C (D = C·B·Cᵀ)
# 1. numpy 로 한 번만 만듦 (scipy 안 씀) → float32 라 조각 계산 메모리가 절반
def _dct_matrix() -> np.ndarray:
    n = np.arange(8)
    c = np.cos(np.pi * (2 * n[None, :] + 1) * n[:, None] / 16.0) * np.sqrt(2.0 / 8.0)
    c[0, :] = np.sqrt(1.0 / 8.0)
    return c.astype(np.float32)


# 계산에 쓰는 고정 배열 (모듈을 불러올 때 한 번만 만듦)
# 1. _C8·_C8T: DCT 행렬과 그 전치 (float32) → _chunk_k 에서 C·B·Cᵀ 로 블록마다 곱함
# 2. _FREQ_ROWS·_FREQ_COLS: DQ_ZIGZAG 의 행·열 번호 배열 → 8×8 계수에서 15 칸을 한 번에 꺼내고 q2 에서 같은 칸을 고름
# 3. _RGB_COMPONENT_IDS: 성분 번호 'R'·'G'·'B' (82, 71, 66) → RGB 그대로 저장한 JPEG 알아보기 (_stored_as_rgb)
_C8 = _dct_matrix()
_C8T = np.ascontiguousarray(_C8.T)
_FREQ_ROWS = np.array([i for i, _ in DQ_ZIGZAG])
_FREQ_COLS = np.array([j for _, j in DQ_ZIGZAG])
_RGB_COMPONENT_IDS = (ord("R"), ord("G"), ord("B"))


# dq_map_status 가 돌려주는 상태 (이슈 #73)
# 1. DQ_OK: 지도가 있음 → stage2 결합 기준
# 2. DQ_NO_TRACE: 표본은 충분한데 이중 압축 무늬가 없음 → stage2 는 칠하지 않음
#    → 0 아니고 범위 안(|k| ≤ DQ_K_MAX)인 계수 ≥ DQ_MIN_COEFS 인 주파수가 DQ_MIN_FREQ 개 이상인데,
#      쓴 주파수(무늬 이득 ≥ DQ_GAIN_MIN)는 DQ_MIN_FREQ 미만
#    → 대개 고품질(q95 안팎 이상)로 한 번만 저장한 사진 (설명은 ela_ghost GHOST_DQ_* 6번)
#    → 반대는 아님: 한 번만 저장해도 q92 이하면 무늬가 잡혀 DQ_OK (합성 실측 q50~92 ok, q95~100 흔적 없음)
# 3. DQ_SPARSE: 그 밖에 흔적을 못 찾은 경우 = 표본 부족 (작은 사진 등, q2 < 1 로 계산 전에 끝난 경우 포함)
#    → 무늬가 없다고 말할 근거가 없으므로 DQ_SKIP 과 같이 예전처럼 ghost 만
# 4. DQ_SKIP: 계산 대상이 아님 = _decode_y 가 None 인 경우 전부
#    (빈 바이트·JPEG 아님·CMYK·RGB 그대로 저장·밝기 표 없음·짧은 변 < 64·draft 결과 이상) → stage2 는 예전처럼 ghost 만
# 5. DQ_FAILED: 예외 → 경고 로그, stage2 는 예전처럼 ghost 만
#    → 잘리거나 깨진 JPEG 는 디코드에서 예외가 나므로 여기 (DQ_SKIP 아님)
DQ_OK = "ok"
DQ_NO_TRACE = "no_trace"
DQ_SPARSE = "sparse"
DQ_SKIP = "skip"
DQ_FAILED = "failed"


# DQ 의심 점수 지도 + 판단 보류 칸 + 상태 (진입점, stage2 결합이 부름, 이슈 #73)
# 1. 입력: 원본 파일 바이트. 출력: (상태, (z, hold) 또는 None)
#    → z = (h//16, w//16) float32, 0~DQ_Z_MAX → 클수록 "다른 블록과 압축 흔적이 다름"
#    → hold = 같은 크기 bool, True = 0 아닌 계수가 적어(DQ_MIN_NONZERO 미만) 판단 보류한 칸 (그 칸 z = 0, 중앙값·MAD 에도 안 들어감)
# 2. 지도가 None 인 이유를 상태로 나눔 (DQ_OK 묶음 주석) → stage2 가 "흔적 없음" 만 따로 처리
#    → DQ_SKIP·DQ_SPARSE·DQ_NO_TRACE 는 경고 없이 조용히 (계산 대상이 아니거나 흔적이 없을 뿐 실패가 아님)
#    → 흔적 없음·표본 부족은 _block_scores 가 같이 돌려주는 "표본 충분 주파수 수" 로 나눔 (추가 계산 없음)
# 3. 어떤 예외도 밖으로 던지지 않음 → 경고 로그 + (DQ_FAILED, None)
def dq_map_status(raw_bytes: bytes) -> tuple[str, tuple[np.ndarray, np.ndarray] | None]:
    try:
        decoded = _decode_y(raw_bytes)
        if decoded is None:
            return DQ_SKIP, None
        y, q2 = decoded
        scored, enough = _block_scores(y, q2)
        del y
        if scored is None:
            return (DQ_NO_TRACE if enough >= DQ_MIN_FREQ else DQ_SPARSE), None
        s8, nonzero8 = scored
        hold = _hold_mask(_to_grid16(nonzero8))
        return DQ_OK, (_robust_z(_to_grid16(s8), hold), hold)
    except Exception:
        logger.warning("DQ 지도 계산 실패 (ghost 만 사용)", exc_info=True)
        return DQ_FAILED, None


# DQ 의심 점수 지도 + 판단 보류 칸 → (z, hold) 또는 None
# 1. dq_map_status 의 지도만 돌려줌 → 반환 형식은 예전과 같음 (상태가 필요 없는 곳·테스트·저장소 밖 측정용)
# 2. None: JPEG 아님 / 밝기 표가 없음 / CMYK·RGB 그대로 저장 등 YCbCr·흑백이 아닌 JPEG / 짧은 변 < 64 / 흔적 없음·표본 부족 / 예외
def dq_map(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    return dq_map_status(raw_bytes)[1]


# DQ 의심 점수 지도만 → (h//16, w//16) float32 또는 None
# 1. dq_map 의 z 만 돌려줌 (보류 칸은 z = 0) → 지도만 볼 때(테스트·저장소 밖 측정) 쓰는 짧은 이름
def dq_z(raw_bytes: bytes) -> np.ndarray | None:
    out = dq_map(raw_bytes)
    return None if out is None else out[0]


# JPEG 바이트 → (밝기 Y (H, W) uint8, 밝기 양자화 표 q2 (8, 8) float64) 또는 None
# 1. 계산하는 것은 YCbCr(Pillow mode RGB)·흑백(L) JPEG 만 → CMYK·YCCK 는 None
#    → RGB 그대로 저장한 JPEG(_stored_as_rgb)도 None: 첫 성분이 밝기가 아니고, draft 뒤 디코드가 실패해 경고가 쌓였음
# 2. 양자화 표는 첫 성분(밝기)이 쓰는 표 번호로 고름 (_luma_table) → 정보가 없거나 이상하면 None
# 3. draft("L", 원래 크기) → YCbCr 사진도 색 변환 없이 밝기 성분만 디코드 (YCbCr 전체를 디코드해 Y 를 꺼낸 것과 같은 값)
#    → 3채널 디코드보다 빠르고 메모리가 적음. 크기가 바뀌었거나(축소 디코드) mode 가 L 이 아니면 None
# 4. 파일에 저장된 방향 그대로 (EXIF 회전 안 함) → JPEG 8×8 격자와 맞음
def _decode_y(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    if not raw_bytes:
        return None
    with Image.open(io.BytesIO(raw_bytes)) as im:
        if im.format not in ("JPEG", "MPO") or im.mode not in ("RGB", "L"):  # MPO 첫 장 = JPEG (stage0 설명)
            return None
        size = im.size
        if min(size) < DQ_MIN_SIDE:
            return None
        if im.mode == "RGB" and _stored_as_rgb(im):
            return None
        q2 = _luma_table(im)
        if q2 is None:
            return None
        im.draft("L", size)
        if im.size != size or im.mode != "L":
            return None
        y = np.asarray(im, dtype=np.uint8)
    return y, q2


# RGB 를 YCbCr 로 바꾸지 않고 그대로 저장한 JPEG 인지
# 1. Adobe APP14 의 transform = 0, 또는 성분 번호가 'R'·'G'·'B' 면 True (libjpeg 가 이 둘로 RGB 저장을 알아봄)
#    → 이런 파일은 첫 성분이 R 이라 밝기 DQ 가 아니고, draft 뒤 디코드가 실패함 → _decode_y 가 조용히 None
def _stored_as_rgb(im: Image.Image) -> bool:
    if "adobe" in im.info and im.info.get("adobe_transform") == 0:
        return True
    layer = getattr(im, "layer", None) or []
    return tuple(c[0] for c in layer if c) == _RGB_COMPONENT_IDS


# 밝기 성분이 쓰는 양자화 표 → (8, 8) float64 또는 None
# 1. Pillow 의 im.layer = 성분마다 (번호, 가로 샘플, 세로 샘플, 양자화 표 번호) → 첫 성분(밝기)의 표 번호로 quantization 에서 꺼냄
#    → 보통 사진은 0 번 표라 예전(quantization[0])과 같음. 밝기에 다른 번호를 쓰는 드문 인코더도 맞는 표를 씀
# 2. layer 가 없거나·모양이 이상하거나·그 번호의 표가 없거나·64 개가 아니면 None
# 3. Pillow quantization 은 자연 순서(행 우선) 64 개
def _luma_table(im: Image.Image) -> np.ndarray | None:
    layer = getattr(im, "layer", None)
    tables = getattr(im, "quantization", None) or {}
    if not layer or not isinstance(layer[0], (tuple, list)) or len(layer[0]) != 4:
        return None
    table = tables.get(layer[0][3])
    if table is None or len(table) != 64:
        return None
    return np.asarray(table, dtype=np.float64).reshape(8, 8)


# 밝기 Y → ((8×8 블록 점수 S8 float32, 0 아닌 k 개수 int16) 각 (H//8, W//8) 또는 None(흔적을 찾지 못함), 표본 충분 주파수 수)
# 1. 블록 줄을 _DQ_ROW_CHUNK 씩 나눠 DCT → 15 개 주파수만 k = round(계수 / q2) 로 int16 저장 + 히스토그램 누적
# 2. 주파수마다 q1 추정(_score_lut) → 이득이 작거나 표본이 적으면 안 씀
# 3. 쓴 주파수가 DQ_MIN_FREQ 미만이면 None. 아니면 표 조회로 블록 점수 합
# 4. 같은 반복에서 쓴 주파수의 0 아닌 k(범위 안) 개수도 셈 → 근거 부족 칸 판단 보류(_hold_mask)에 씀 (블록당 최대 15)
# 5. 표본 충분 주파수 수 = 히스토그램(k=0·범위 밖 뺀) 합 ≥ DQ_MIN_COEFS 인 주파수 개수 (_score_lut 의 표본 기준과 같음)
#    → dq_map_status 가 None 을 흔적 없음·표본 부족으로 나눔. q2 < 1 이면 계산 전에 끝나 0
def _block_scores(y: np.ndarray, q2: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray] | None, int]:
    bh, bw = y.shape[0] // 8, y.shape[1] // 8
    q_freq = q2[_FREQ_ROWS, _FREQ_COLS].astype(np.float32)            # (15,)
    if not np.all(q_freq >= 1):
        return None, 0

    ks = np.empty((DQ_N_FREQ, bh, bw), dtype=np.int16)
    hist = np.zeros((DQ_N_FREQ, _LUT_LEN), dtype=np.int64)
    for r0 in range(0, bh, _DQ_ROW_CHUNK):
        r1 = min(bh, r0 + _DQ_ROW_CHUNK)
        k = _chunk_k(y, r0, r1, bw, q_freq)                           # (15, r1-r0, bw) int16
        ks[:, r0:r1] = k
        for f in range(DQ_N_FREQ):
            hist[f] += np.bincount((k[f] + _K_OUT).ravel(), minlength=_LUT_LEN)
        del k
    hist[:, _K_OUT] = 0       # k = 0 제외
    hist[:, 0] = 0            # 범위 밖 (−81)
    hist[:, -1] = 0           # 범위 밖 (+81)
    enough = int((hist.sum(axis=1) >= DQ_MIN_COEFS).sum())

    s8 = np.zeros((bh, bw), dtype=np.float32)
    nonzero8 = np.zeros((bh, bw), dtype=np.int16)
    used = 0
    for f in range(DQ_N_FREQ):
        lut = _score_lut(hist[f], float(q_freq[f]))
        if lut is None:
            continue
        s8 += lut[ks[f].astype(np.intp) + _K_OUT]
        nonzero8 += (ks[f] != 0) & (np.abs(ks[f]) <= DQ_K_MAX)
        used += 1
    del ks
    return ((s8, nonzero8) if used >= DQ_MIN_FREQ else None), enough


# 블록 줄 r0..r1 의 15 개 주파수 k → (15, r1−r0, bw) int16
# 1. 픽셀 − 128 → (줄, 열, 8, 8) 블록 → C·B·Cᵀ (numpy matmul) → 필요한 15 칸만 꺼냄
# 2. k = rint(계수 / q2), ±_K_OUT 로 잘라 int16 (범위 밖 표시 포함)
def _chunk_k(y: np.ndarray, r0: int, r1: int, bw: int, q_freq: np.ndarray) -> np.ndarray:
    n = r1 - r0
    pix = y[r0 * 8:r1 * 8, :bw * 8].astype(np.float32)
    pix -= 128.0
    blocks = pix.reshape(n, 8, bw, 8).transpose(0, 2, 1, 3)           # (n, bw, 8, 8)
    del pix
    coef = np.matmul(np.matmul(_C8, blocks), _C8T)                    # (n, bw, 8, 8)
    del blocks
    sel = coef[..., _FREQ_ROWS, _FREQ_COLS]                           # (n, bw, 15)
    del coef
    sel /= q_freq
    np.rint(sel, out=sel)
    np.clip(sel, -_K_OUT, _K_OUT, out=sel)
    return np.ascontiguousarray(sel.transpose(2, 0, 1)).astype(np.int16)


# 한 주파수의 히스토그램 → 블록 점수 표 (길이 _LUT_LEN float32) 또는 None(이 주파수는 안 씀)
# 1. 0 아닌 계수 < DQ_MIN_COEFS → None
# 2. q1 = 1..DQ_Q1_MAX (q1 ≠ q2) 중 평균 로그 우도 Σ h·log(0.8·n + 0.2) / Σ h 가 가장 큰 q1
#    → 최대 이득 < DQ_GAIN_MIN 이면 None (무늬가 거의 없음)
# 3. 표 = log(clip(n(k), 0.05, 8)), k=0·범위 밖은 0
def _score_lut(hist: np.ndarray, q2: float) -> np.ndarray | None:
    tot = float(hist.sum())
    if tot < DQ_MIN_COEFS:
        return None
    h = hist[1:-1].astype(np.float64)                                 # −80..80
    best_gain, best_n = 0.0, None
    for q1 in range(1, DQ_Q1_MAX + 1):
        if q1 == q2:
            continue
        n = _n_table(q1, q2)
        gain = float((h * np.log(DQ_MIX * n + (1.0 - DQ_MIX))).sum() / tot)
        if gain > best_gain:
            best_gain, best_n = gain, n
    if best_n is None or best_gain < DQ_GAIN_MIN:
        return None
    lut = np.zeros(_LUT_LEN, dtype=np.float32)
    lut[1:-1] = np.log(np.clip(best_n, DQ_L_MIN, DQ_L_MAX))
    lut[_K_OUT] = 0.0
    return lut


# 이중 양자화 주기 모델 n(k), k = −DQ_K_MAX..DQ_K_MAX (길이 161, 평균 1)
# 1. 첫 저장 값 = q1 의 배수 u·q1 → 두 번째 양자화로 k = round(u·q1 / q2) 에 떨어지는 개수
# 2. 칸당 평균 개수(q2 / q1)로 나눔 → 무늬가 없으면 모든 칸 1
def _n_table(q1: int, q2: float) -> np.ndarray:
    umax = int((DQ_K_MAX + 1) * q2 / q1) + 2
    u = np.arange(-umax, umax + 1)
    k = np.rint(q1 * u / q2).astype(np.int64)
    k = k[np.abs(k) <= DQ_K_MAX]
    counts = np.bincount(k + DQ_K_MAX, minlength=2 * DQ_K_MAX + 1).astype(np.float64)
    return counts / (q2 / q1)


# 8×8 블록 값 → 16×16 격자 (bh//2, bw//2) float64 — 2×2 합 (블록 점수 S8·0 아닌 k 개수 둘 다 씀)
# 1. 홀수 줄·열 끝은 버림 → (H//16, W//16) = ela_ghost 점수와 같은 크기
def _to_grid16(v8: np.ndarray) -> np.ndarray:
    gh, gw = v8.shape[0] // 2, v8.shape[1] // 2
    return v8[:gh * 2, :gw * 2].reshape(gh, 2, gw, 2).sum(axis=(1, 3), dtype=np.float64)


# 근거 부족 칸 표시 (gh, gw) bool → True = 판단 보류
# 1. 칸의 0 아닌 k 개수 < DQ_MIN_NONZERO (설명은 DQ_MIN_NONZERO 묶음 주석)
def _hold_mask(nonzero16: np.ndarray) -> np.ndarray:
    return nonzero16 < DQ_MIN_NONZERO


# 격자 점수 → robust z (gh, gw) float32, 0~DQ_Z_MAX
# 1. z = (중앙값 − S) / (1.4826·MAD) → 점수가 유독 작은(무늬와 안 맞는) 블록이 양수
# 2. hold(판단 보류) 칸은 중앙값·MAD 계산에서 빼고 z = 0 → hold 를 안 주면 모든 칸으로 계산
# 3. 빈 격자·남은 칸 없음·MAD < DQ_MAD_MIN → 전부 0. NaN·Inf 는 0 / DQ_Z_MAX
def _robust_z(s16: np.ndarray, hold: np.ndarray | None = None) -> np.ndarray:
    out = np.zeros(s16.shape, dtype=np.float32)
    values = s16 if hold is None else s16[~hold]
    if values.size == 0:
        return out
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    if not np.isfinite(mad) or mad < DQ_MAD_MIN:
        return out
    z = (med - s16) / (DQ_MAD_SCALE * mad)
    z = np.nan_to_num(z, nan=0.0, posinf=DQ_Z_MAX, neginf=0.0)
    out[:] = np.clip(z, 0.0, DQ_Z_MAX)
    if hold is not None:
        out[hold] = 0.0
    return out
