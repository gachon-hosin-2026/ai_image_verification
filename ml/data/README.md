# 데이터

이미지 파일은 Git 에 올리지 않습니다. (`data/raw`, `data/processed` 는 `.gitignore` 로 막혀 있음)
Git 에는 `manifests/` 의 CSV(어떤 이미지가 어느 세트인지)만 올립니다.
이미지 공유는 팀 Google Drive 또는 Hugging Face Hub(비공개)로 합니다.

## 폴더 배치

```
data/
├── raw/                          # 받은 그대로 (Git X)
│   ├── real/                     # 실사 (하위 폴더 자유)
│   ├── ai/
│   │   ├── sd14/                 # 생성기별 폴더
│   │   └── midjourney/
│   ├── unseen/                   # 학습에 쓰지 않을 생성기 → 세트 D
│   │   └── dalle3/
│   └── own/                      # 팀이 직접 찍거나 만든 이미지 (실환경 테스트용)
├── processed/                    # 02·03 단계 결과 (Git X)
└── manifests/                    # 세트별 목록 CSV (Git O)
```

## 데이터 출처

| 용도 | 데이터셋 | 비고 |
|---|---|---|
| 학습 | Tiny-GenImage (실사는 ImageNet) | CC BY-NC-SA. `00_download_tiny_genimage.py` |
| 학습 | Synthbuster 생성기 원본 + RAISE 실사 | Synthbuster CC BY-NC-SA. DALL·E 3, Firefly 는 세트 D 로 빼 둠 |
| 일반화 (세트 D) | Synthbuster 의 DALL·E 3, Firefly | 학습에 안 쓴 생성기 |
| 최신 생성기 학습, 시험 | OpenFake (ComplexDataLab) core, reddit | CC BY-NC 4.0. GPT Image 1.5, 2, Nano Banana Pro, Midjourney 7, Flux 2 등. train 묶음은 학습, 시험 목록(core test, reddit)은 exp021 부터 절반만 학습하고 나머지 절반으로 시험. `00_download_openfake.py` 로 일부만 받음 |
| 최신 상용 생성기 학습 | T2I-CoReBench-Images, Qwen-Image-Bench | Apache-2.0. gpt-image-2 포함 |
| 메타 분류기 실험 | FODB 폰 원본 | `11_build_native.py` |
| 실환경 경로 | 팀 폰 사진(실제 카톡, 인스타, 캡처본 포함), 팀이 앱으로 만든 AI 사진, 팀 시험 폴더 | 인물 없는 사진 위주 |

- 실사와 AI 이미지의 **주제와 개수를 비슷하게** 맞추기 (내용 차이로 구분하는 것 방지)
- 각 데이터셋의 **라이선스를 확인**하고 보고서에 출처 명시
- 서비스 사용자가 올린 사진은 학습 데이터 활용에 동의한 업로드 사진만 공용 서버의 `TRAIN_EXPORT_DIR` 로 따로 모음

## 실제 유통 경로 테스트셋 만들기 (팀 전원)

`03_augment.py` 의 변형은 흉내일 뿐이라, 실제 경로를 거친 이미지로 따로 확인합니다.
촬영 규칙·생성기 배정·카톡/캡처 방법·파일 이름은 **[docs/test-set-guide.md](../../docs/test-set-guide.md)** 를 따릅니다.
- 원본은 `raw/own/`, 경로별 버전은 `raw/own_routes/kakao/`, `raw/own_routes/capture/` 에 같은 파일 이름으로
- 팀 시험 폴더(realtest, 186장)는 **exp023 학습에 씀** → exp023 의 이 폴더 정확도는 보고 수치로 쓰지 않음
- 새로 찍은 팀원 사진 199장은 **학습에 쓰지 않고 시험에만 씀** (사이트의 "진짜 사진 오판 3%" 수치)
