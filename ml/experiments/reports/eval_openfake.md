# OpenFake 최신 생성기 시험 (exp003 · exp013)

- 담당: 호선 · 실행: 2026-12-03 ~ 12-04 (CPU, i7-10700)
- 데이터: OpenFake (CC BY-NC 4.0) `00_download_openfake.py` 로 일부만 받음, **시험 전용 (세트 X)**
  - core/test: 실사 ImageNet 300 · DOCCI 300, AI 20종 2,374 (생성기마다 55~150)
  - reddit/test: 실사 600 · AI 600 (모두 인터넷 JPEG, 1장은 형식 오류로 제외)
- 방법: `eval_service.py` = backend Stage 0·3 + `detector.onnx` (서버와 같은 값), 기준 0.5
  - 변형: orig 그대로 / jpeg75 같은 크기 재압축 / sns 50% 축소 + JPEG 75
- 요약 CSV: `experiments/eval/openfake_{core,reddit}_{exp003,exp013}.csv`

## 결과

| | exp003 orig | exp013 orig | exp013 sns |
| --- | --- | --- | --- |
| AI 20종 잡은 비율 | 84.2% | 68.3% | 74.3% |
| 실사 DOCCI 를 실사로 본 비율 | 31.7% | **77.3%** | 70.3% |
| 실사 ImageNet 을 실사로 본 비율 | 90.0% | 98.7% | 96.0% |
| AUC (DOCCI 실사 vs AI 20종) | 0.643 | **0.804** | 0.802 |
| Reddit: AI 잡은 비율 / 실사 맞힌 비율 / AUC | 89.8% / 24.4% / 0.602 | 65.5% / 51.6% / 0.614 | — |

exp013 생성기별 (orig, AI 잡은 비율 · AUC 는 실사 600장 대비)

| 잘 잡음 (80% 이상) | 중간 | 약함 (60% 미만) |
| --- | --- | --- |
| Lumina 92.8% · Ideogram 2 85.0% · Wan 2.5 84.7% · Frames 82.0% · Aurora 80.4% | Ernie-turbo 78.7% · Recraft v2 76.3% · MJ7 74.7% · Veo 3 72.0% · Recraft v3 70.0% · GPT Image 1.5 65.3% · Illustrious 64.7% | Nano Banana Pro 57.9% · z-image 57.3% · Seedream 5 54.2% · GPT Image 2 52.1% · **Flux.2 30.7%** |

## 해석

1. exp003 은 학습 실사와 같은 출처(ImageNet)만 실사로 보고 나머지는 대부분 AI 로 판정 → AI 를 잘 잡는 것처럼 보였던 것. exp013 은 처음 보는 실사(DOCCI)도 77% 를 실사로 봄 → **편향 제거가 실제로 효과가 있음**
2. exp013 의 약점은 **가장 최신 상용 생성기** (GPT Image 2, Nano Banana Pro, Seedream 5, Flux.2) → 절반 가까이 실사로 놓침. 학습에 없던 세대
3. Reddit (실제로 퍼진 JPEG) 은 두 모델 모두 AUC 0.6 수준 → 인터넷에서 여러 번 저장·편집된 이미지는 아직 어려움
4. 재압축(sns)하면 AI 는 더 잡고 실사 오탐도 늘어남 → 압축을 AI 쪽 신호로 조금 쓰고 있음

## 주의

- ImageNet 실사는 학습 데이터와 같은 출처라 실사 판정이 좋게 나옴 → 실사 성능은 DOCCI 기준으로 볼 것
- OpenFake 는 AI 일부만 PNG (MJ7·Ideogram 등) → orig 보다 jpeg75·sns 결과가 공정
- 이 세트는 시험 전용. 이 결과로 학습·기준값을 바꾸면 그 뒤 수치는 "튜닝 후" 로 표시
