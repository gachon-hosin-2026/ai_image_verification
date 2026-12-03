# 데이터

⚠️ **이미지 파일은 Git 에 올리지 않습니다.** (`data/raw`, `data/processed` 는 `.gitignore` 로 막혀 있음)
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

## 데이터 출처 (후보)

| 용도 | 데이터셋 | 비고 |
|---|---|---|
| 학습 (세트 A·B·C) | GenImage 일부 생성기 | 비상업·학술용 라이선스. 전체가 매우 크므로 생성기 2~3개에서 수천 장만 샘플링 |
| 학습 (대안) | DRAGON | 확산 모델 25종, Hugging Face 에서 일부만 받기 |
| 일반화 (세트 D) | Synthbuster + RAISE-1k 실사 | 12.4GB, 압축 손상이 없는 원본이라 변형 실험에 적합 |
| 실환경 경로 | 팀 자체 촬영·생성 + 실제 카톡·인스타·캡처본 | 인물 없는 사진 위주 |
| 최신 생성기 시험 (세트 X) | OpenFake (ComplexDataLab, CC BY-NC 4.0) core/test · reddit/test | **시험 전용**. GPT Image 1.5·2, Nano Banana Pro, Midjourney 7, Flux 2 등. `00_download_openfake.py` 로 일부만 받음 |

- 실사와 AI 이미지의 **주제와 개수를 비슷하게** 맞추기 (내용 차이로 구분하는 것 방지)
- 각 데이터셋의 **라이선스를 확인**하고 보고서에 출처 명시
- 서비스 사용자가 올린 이미지는 학습 데이터로 쓰지 않음 (팀 합의 사항에 따름)

## 실제 유통 경로 테스트셋 만들기 (팀 전원)

`03_augment.py` 의 변형은 흉내일 뿐이라, 실제 경로를 거친 이미지로 따로 확인합니다.
촬영 규칙·생성기 배정·카톡/캡처 방법·파일 이름은 **[docs/test-set-guide.md](../../docs/test-set-guide.md)** 를 따릅니다.
- 원본은 `raw/own/`, 경로별 버전은 `raw/own_routes/kakao/`, `raw/own_routes/capture/` 에 같은 파일 이름으로
- 이 세트는 **학습·메타 분류기·기준값 조정에 쓰지 않음** (평가 전용)
