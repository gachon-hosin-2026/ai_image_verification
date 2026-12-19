# ml — AI 학습·평가 코드

서비스(backend)에서 쓰는 **모델을 만드는 곳**입니다.
데이터 준비 → 피처 추출 → 헤드 학습·평가 → ONNX 내보내기를 번호 순서대로 실행합니다.
서비스 코드는 `backend/`, 모델을 만드는 코드는 `ml/` 로 나눕니다.

> 이 폴더는 CODEOWNERS 대상입니다. PR 은 다른 팀원 1명 승인이 있어야 병합됩니다.

## 폴더 구조

```
ml/
├── README.md
├── requirements.txt        # 학습용 패키지 (backend 와 별도)
├── common.py               # 공통 함수 (설정, 시드, 라벨, manifest, 피처 캐시)
├── backbones.py            # 백본 불러오기 + 입력 전처리 (timm / open_clip)
├── mlp_head.py             # 작은 MLP 판단층 (exp018~, 서버 모델 exp023)
├── configs/                # 실험 설정 (실험 1개 = 파일 1개)
│   └── exp000_baseline.yaml
├── scripts/                # 번호 순서대로 실행
│   ├── 00_*.py                 # 데이터 받기, 편향 제거, 추가 데이터 넣기
│   ├── 01_build_manifest.py    # 이미지 목록 + 세트 분리 (A/B/C/D)
│   ├── 02_normalize.py         # 형식·크기 통일, 메타데이터 제거
│   ├── 03_augment.py           # 카톡·캡처·재압축·업스케일 변형 생성
│   ├── 04_extract_features.py  # 백본 피처 한 번만 뽑아 저장 (CPU 가능)
│   ├── 05_train_head.py        # 헤드 학습 + 평가 + results.csv 기록
│   ├── 06_export_onnx.py       # 백본+헤드 → backend 용 detector.onnx
│   ├── 06b_export_fusion.py    # 여러 판단층(MLP 포함) 평균 + 기준값 보정 → detector.onnx (exp015~)
│   ├── check_onnx.py           # detector.onnx 를 서버와 같은 전처리로 폴더별 점검 (backend 설치 없이)
│   ├── 07_meta_features.py     # backend Stage 0~3 코드로 Stage 4 입력 7개 계산 (세트 B·C·D)
│   ├── 07b_spectrum_features.py # 메타 실험용 추가 피처 (자세한 스펙트럼, 사진 상태)
│   ├── 08_train_meta.py        # 메타 분류기 학습, 평가 (서버용 파일은 10 으로 만듦)
│   ├── 09_meta_diagnose.py     # 메타 분류기가 딥러닝만 쓸 때보다 나아지지 않는 이유 진단
│   ├── 10_meta_experiment.py   # 설정 파일로 메타 실험, --save 로 서버용 meta_xgb.joblib
│   ├── 11_build_native.py      # 원본 해상도 메타 데이터 (FODB 폰 원본 + Synthbuster)
│   ├── eval_service.py         # 서버와 같은 경로로 딥러닝 확률 평가
│   ├── eval_fieldtest.py       # 실환경 테스트셋을 서버 Stage 0~5 그대로 최종 점수로 평가
│   └── inspect_images.py       # 사진 형식, 크기, JPEG 품질, EXIF 확인
├── data/                   # 이미지는 Git 에 올리지 않음
│   ├── README.md           #   데이터 받는 곳·폴더 배치
│   └── manifests/          #   세트별 파일 목록 CSV (이것만 커밋)
└── experiments/
    ├── results.csv         # 모든 실험 결과 누적 (커밋)
    ├── reports/            # 실험별 짧은 메모 (커밋)
    ├── eval/               # eval_service 결과 CSV (커밋)
    └── runners/            # 실험 실행 기록
```

## 처음 한 번만

```bash
cd ml
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS: source .venv/bin/activate
pip install -r requirements.txt
```
GPU 가 없어도 됩니다. 백본은 동결하고 피처를 한 번만 뽑기 때문에 CPU 로도 돌아갑니다.

## 실행 순서

데이터 배치는 [data/README.md](data/README.md) 참고. 아래는 `ml/` 폴더에서 실행합니다.

```bash
# 1. 이미지 목록 만들고 세트 나누기
python scripts/01_build_manifest.py \
  --real data/raw/real \
  --ai data/raw/ai/sd14:sd14 --ai data/raw/ai/midjourney:midjourney \
  --unseen data/raw/unseen/dalle3:dalle3 \
  --out data/manifests/base.csv

# 2. 형식·크기 통일 (PNG, 메타데이터 제거)
python scripts/02_normalize.py --manifest data/manifests/base.csv --out-dir data/processed/normalized

# 3. 유통 경로 변형 만들기
python scripts/03_augment.py --manifest data/manifests/normalized.csv --out-dir data/processed/augmented

# 4~5. 실험 설정 파일 하나로 피처 추출 → 헤드 학습·평가
python scripts/04_extract_features.py --config configs/exp000_baseline.yaml
python scripts/05_train_head.py --config configs/exp000_baseline.yaml

# 6. 서비스용 ONNX 내보내기 (가장 좋은 실험 하나만)
python scripts/06_export_onnx.py --config configs/exp000_baseline.yaml
#   → artifacts/exp000_baseline/detector.onnx 를 backend/models/ 에 복사

# 7. Stage 4 메타 분류기용 수치 (backend 패키지 필요: pip install -r ../backend/requirements.txt)
#   6 에서 만든 detector.onnx 로 세트 B·C·D 의 Stage 1~3 수치 계산 → B 로 학습, C·D 로 평가
python scripts/07_meta_features.py --manifest data/manifests/augmented.csv \
  --onnx artifacts/exp000_baseline/detector.onnx --out artifacts/meta/exp000/features.csv

# 10. 메타 분류기 학습, 평가. 피처 CSV 와 설정은 설정 파일에 적음 (예: exp026 = 서비스 모델 exp023 용)
python scripts/10_meta_experiment.py --config configs/exp026_dl023_meta_gate_lr_calib.yaml --save
#   → artifacts/exp026_dl023_meta_gate_lr_calib/meta_xgb.joblib 를 backend/models/ 에 복사하고 .env 에 SCORE_MODE=meta
#   → exp023 에서는 효과가 없어 서비스 기본은 dl (이슈 #108)
#   → 08_train_meta.py 로 만든 파일은 구간(gate)과 모델 지문이 없어 서버가 받지 않음
```

## 압축 편향 맞추기 (`--jpeg-match`)

GenImage·DRAGON 같은 공개 데이터셋은 **실사 = 이미 압축된 JPEG(ImageNet), AI = 압축 안 된 PNG** 입니다.
PNG 로 통일해도 픽셀에 남은 압축 흔적은 그대로라, 모델이 "압축 흔적 = 실사" 를 배웁니다.
(exp000 에서 AI 이미지를 JPEG 로 압축하면 'AI 놓침' 이 0.19 → 0.48 로 뛴 것이 그 증상)

"Fake or JPEG?" (Grommelt et al., 2024) 방식으로 맞춥니다.

원본 이미지가 없으면 먼저 내려받습니다. **원래 파일 바이트 그대로** 저장해야 실사 JPEG 의 품질을 알아낼 수 있습니다.

```bash
pip install datasets
python scripts/00_download_tiny_genimage.py --per-class 1200 --real-per-class 3600 \
  --generators real sd15 midjourney adm glide vqdm wukong
python scripts/01_build_manifest.py --real data/raw/real \
  --ai data/raw/ai/sd15:sd15 --ai data/raw/ai/midjourney:midjourney --ai data/raw/ai/adm:adm \
  --unseen data/raw/ai/glide:glide --unseen data/raw/ai/vqdm:vqdm --unseen data/raw/ai/wukong:wukong \
  --out data/manifests/base.csv
```

```bash
python scripts/02_normalize.py --manifest data/manifests/base.csv --size 256 --jpeg-match 96 \
  --out-dir data/processed/normalized_jpeg96 --out-manifest data/manifests/normalized_jpeg96.csv
python scripts/03_augment.py --manifest data/manifests/normalized_jpeg96.csv \
  --out-dir data/processed/augmented_jpeg96 --out-manifest data/manifests/augmented_jpeg96.csv
```

- 실사: 이미 **품질 96** 으로 압축된 JPEG 만 남김 (품질은 파일의 양자화 표로 추정, ImageNet 은 대부분 96)
- AI: PNG 면 **원래 크기에서 품질 96 으로 압축한 뒤** 자름 (실사와 같은 순서), 이미 JPEG 이면 품질 96 인 것만 남김
- 실행 끝에 제외된 이유와 세트별 실사/AI 개수가 출력됨 → 한쪽이 너무 줄었는지 확인
- 실험: `configs/exp003_jpeg96.yaml` (맞춘 데이터로 학습·평가), `configs/exp003b_bias_check.yaml` (기존 데이터로 학습 → 맞춘 데이터로 평가)

**결과 요약 ([reports/exp003.md](experiments/reports/exp003.md))**: 압축을 맞추면 깨끗한 사진 성능이 크게 오르지만(처음 보는 생성기 AUC 0.887 → 0.971), 증강 없이는 강하게 압축된 실사의 70% 이상을 AI 로 판정합니다. **압축 맞춤 + 증강(exp003) 을 추천**합니다.
이후 크기·압축을 모두 무작위로 섞는 방식(exp004·005, `00_prepare_debias.py`)이 나왔고, 지금 서비스 모델은 **exp023** 입니다 (아래 "최신 생성기 학습").

설정 파일에 `eval_manifest` 를 넣으면 **학습은 `manifest`, 평가는 `eval_manifest`** 로 합니다.
세트(A/B/C/D)는 같은 `base.csv` 에서 나온 manifest 끼리는 똑같이 나뉘므로 누수가 생기지 않습니다.

## 서비스 경로 그대로 시험하기 (`eval_service.py`)

학습 코드가 아니라 **backend Stage 0·3 + `detector.onnx`** 로 실사 확률을 계산합니다. 서버가 실제로 내는 값과 같습니다.
외부 시험 세트(세트 X)와 실환경 테스트셋([docs/test-set-guide.md](../docs/test-set-guide.md))에 씁니다. 처음에는 시험 전용이었지만 **exp021 부터 OpenFake 절반을, exp023 은 팀 시험 폴더(realtest)도 학습**했습니다 → 아래 "최신 생성기 학습"의 주의 참고.

```bash
pip install -r ../backend/requirements.txt   # backend 코드를 import 함

# OpenFake 최신 생성기 (필요한 묶음만 받음)
python scripts/00_download_openfake.py --config core --index-only            # 생성기별 장수만 보기
python scripts/00_download_openfake.py --config core --per-model 300 --per-real 600 --max-gb 12
python scripts/00_download_openfake.py --config reddit --per-model 600 --per-real 600 --max-gb 4
python scripts/eval_service.py --manifest data/manifests/openfake_core.csv \
  --onnx artifacts/exp013_ensemble/detector.onnx --name openfake_core_exp013 --variants orig,jpeg75,sns

# 실환경 테스트셋 (드라이브 testset/ 을 data/raw/testset 에 받은 뒤)
python scripts/eval_service.py --fieldtest-dir data/raw/testset \
  --onnx artifacts/exp013_ensemble/detector.onnx --name fieldtest_exp013
```

- 결과: `experiments/eval/<name>.csv` (커밋) = 생성기별 AI 잡은 비율, 실사 출처별 맞힌 비율, 생성기별 AUC
- 변형: `orig` 그대로 / `jpeg75` 같은 크기 재압축 / `sns` 50% 축소 + JPEG 75 (서버 재압축 테스트와 같음)
- OpenFake core 의 실사 중 `imagenet` 은 학습 데이터(Tiny-GenImage 실사)와 같은 출처라 점수가 좋게 나올 수 있음 → `docci` 를 같이 볼 것
- 플랫폼(중고거래 앱·메신저)이 사진을 어떻게 바꾸는지는 `inspect_images.py --dir <폴더>` 로 형식·크기·JPEG 품질·EXIF 를 확인

## 최신 생성기 학습 (exp014~023, 서버 모델 exp023)

자세한 내용과 결과는 [reports/exp014-023_dl.md](experiments/reports/exp014-023_dl.md). 실행 기록은 `experiments/runners/`.

| 스크립트 | 하는 일 |
|---|---|
| `00_download_openfake.py --split train --index-files 40` | OpenFake core/train 일부 받기 (train 은 파일이 많아 목록을 골고루 일부만 만듦) |
| `00_add_openfake_train.py` | OpenFake train → 세트 A, validation → B·C 반씩 (편향 제거 v2) |
| `00_get_extra_ai.py` · `00_add_extra_ai.py` | T2I-CoReBench-Images · Qwen-Image-Bench (최신 상용 생성기, gpt-image-2 포함) → 프롬프트 해시로 A 75 · B 10 · C 15 |
| `00_add_openfake_more.py` | OpenFake test·reddit 도 학습 (팀 시험 목록은 row_id 해시로 **절반만** 학습) |
| `00_add_app_ai.py` | 팀원이 앱으로 만든 AI 사진 → 팀 시험과 같은 사진 제외, 20% 시험용, 나머지 여러 버전 |
| `00_add_team_folder.py` | 팀 시험 폴더(realtest) 전체를 학습에 (서비스용 최종판 exp023 만) |
| `06b_export_fusion.py --config configs/exp023_final.yaml` | MLP 판단층 + 기준값 0.7 을 파일 안에 넣어 detector.onnx (backend 그대로) |

- **exp021 부터 `openfake_core.csv`·`openfake_reddit.csv` 의 절반을 학습에 씀** → 이 모델을 `eval_service.py` 로 OpenFake 시험할 때는
  학습 안 한 절반만 봐야 공정함 (`00_add_openfake_more.keep_for_test(group_id, 42, 0.5)` 가 True 인 사진)
- exp023 은 팀 시험 폴더(realtest)도 학습함 → 그 폴더 정확도는 보고 수치로 쓰지 않음

## 세트 규칙 (데이터 누수 방지)

| 세트 | 비율 | 용도 |
|---|---|---|
| A | 60% | 헤드 학습 |
| B | 20% | 메타 분류기 학습, 확률 보정, 등급 경계 결정 |
| C | 20% | 최종 테스트. **학습에 절대 사용 금지** |
| D | 별도 | 학습에 안 쓴 생성기 (`--unseen`) → 일반화 성능 |

- 같은 원본에서 나온 변형(카톡·캡처 등)은 `group_id` 가 같고, **항상 같은 세트**에 들어갑니다.
- 세트 분리는 `group_id` 해시로 정해져서, 다시 실행해도 같은 결과가 나옵니다.
- 라벨: `label = 1` 실사, `label = 0` AI 생성 (backend 의 "클래스 1 = 실사" 와 같음)

## 실험 규칙

1. **실험 1개 = Issue 1개 + 설정 파일 1개** (`configs/expNNN_이름.yaml`)
2. **한 번에 하나만 바꾸기** (백본, 증강, 입력 방식 등)
3. 결과는 `05_train_head.py` 가 `experiments/results.csv` 에 자동으로 한 줄 추가 → 그 파일을 커밋
4. 해석은 `experiments/reports/expNNN.md` 에 3~5줄 (템플릿: `reports/TEMPLATE.md`)
5. 정확도가 비정상적으로 높으면(95% 이상) **먼저 누수·지름길 학습을 의심**
6. 보고서·발표에는 **직접 돌린 수치만** 사용

## backend 와 맞춰야 하는 것

| 항목 | 현재 backend | 이 폴더 |
|---|---|---|
| 모델 입력 | 짧은 변 288 로 축소 → 가운데 256 → 224 BICUBIC, ImageNet 정규화 (`stage3_model.py` `prepare_input`) | exp004~exp023 같은 규칙 (`00_prepare_debias.py`) |
| 모델 출력 | 실사 확률 `p_real` + 의심 영역 지도 `patch_map` | `06b_export_fusion.py`(서비스 모델)와 `06_export_onnx.py` 모두 두 출력을 냄 (06 의 `patch_map` 은 지원하는 백본만) |
| 파일 이름 | `backend/models/detector.onnx` | 같은 이름으로 내보냄 |
| 메타 분류기 | `backend/models/meta_xgb.joblib` (`10_meta_experiment.py --config configs/exp026_dl023_meta_gate_lr_calib.yaml --save --onnx <detector.onnx>`, .env META_CLASSIFIER_FILE), 입력 순서 `stage4_ensemble.FEATURE_ORDER` | `07`·`10` 이 backend 코드를 그대로 import 해서 같은 순서로 학습·저장. XGBoost 는 pickle 이 아니라 XGBoost 자체 형식(`model_format: xgboost-ubj`)으로 저장 → Colab(Linux)에서 만든 파일도 Windows 서버에서 읽힘 |

- Stage 0 의 `model_tensor`(전체를 224 로 축소)는 원본을 쓸 수 없을 때만 Stage 3 가 대신 씀 (`stage3_model.run_model`)
- 자르는 크기·순서가 다른 모델을 서비스에 넣으면 **같은 PR 에서** `stage3_model.py` 의 `prepare_input` 을 고치세요.
- `detector.onnx` 를 바꾸면 메타 분류기도 그 모델로 07·10 을 다시 돌려야 함 (`dl_human_prob` 분포가 달라짐)

## Git 에 올리지 않는 것

이미지(`data/raw`, `data/processed`), 피처(`artifacts/`), 모델 파일(`*.pt`, `*.onnx`, `*.joblib`), 가상환경.
데이터·모델 공유는 Google Drive 또는 Hugging Face Hub(비공개)로 합니다.
