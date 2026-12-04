# infra/benchmark — 모델 서빙 성능 측정

Stage 3 딥러닝 모델(`detector.onnx`)이 **CPU 서버에서 얼마나 무겁고 빠른지** 잽니다.
이 숫자로 클라우드 VM 크기와 최종 백본(ConvNeXt vs CLIP)을 정합니다.

## 무엇을 재나

| 항목 | 뜻 | 어디에 쓰나 |
| --- | --- | --- |
| 파일 | `detector.onnx` 크기 | 배포 이미지·다운로드 시간 |
| 불러오기 | 서버 시작 때 모델을 메모리에 올리는 시간 | 재시작·배포 중 끊김 시간 |
| 메모리 | 모델을 올리고 추론할 때 늘어나는 메모리 (파이썬 기본 사용량 제외) | VM 램 크기 |
| 한 장 (p50 / p95) | 사진 1장 추론 시간 (중간값 / 느린 5%) | 응답 시간, 부하 테스트 기준 |

- backend `stage3_model.py` 와 같은 조건: `CPUExecutionProvider`, 입력 `(1, 3, 224, 224)` 한 장씩
- **모델 추론만** 잰 숫자입니다. 이미지 읽기·Stage 1·2(ELA, FFT)·히트맵 저장 시간은 빠져 있음 → 전체 응답 시간은 부하 테스트(`infra/loadtest/`)에서 잼
- 스레드 1·2·4 = vCPU 1·2·4 개 VM 의 **대략적인** 속도. 클라우드 vCPU 는 데스크톱 코어보다 느린 경우가 많아서, **VM 에서 다시 재는 게 정확**합니다

## 실행

```bash
# 1. 모델 만들기 (ml/ 폴더, ml/.venv)
cd ml
python scripts/06_export_onnx.py --config configs/exp003_jpeg96.yaml          # ConvNeXt (진짜 헤드)
python ../infra/benchmark/make_bench_head.py --config ../infra/benchmark/configs/clip_vitl14.yaml
python scripts/06_export_onnx.py --config ../infra/benchmark/configs/clip_vitl14.yaml  # CLIP (측정용 임시 헤드, 가중치 1.7GB 다운로드)

# 2. 측정 (저장소 루트에서). onnxruntime·numpy 만 있으면 됨 → 서버에서는 backend venv 로 실행 가능
cd ..
python infra/benchmark/bench_onnx.py --label hosun-pc \
  --model convnext=ml/artifacts/exp003_jpeg96/detector.onnx \
  --model clip=ml/artifacts/bench_clip_vitl14/detector.onnx
```

- 결과는 `results/<label>.csv` 에 한 줄씩 쌓임 (커밋). VM 에서 잴 때는 `--label azure-b2s` 처럼 VM 이름으로
- CLIP 헤드는 **측정용 임시 헤드**라 점수는 의미 없음 (속도·메모리는 백본이 정하므로 결과는 같음). 서비스에 쓰지 말 것

## 결과 (2026-12-01, 호선 PC)

i7-10700 (8코어 16스레드) · Windows 10 · onnxruntime 1.32.0 · 30회 측정 (예열 3회)

| 모델 | 파일 | 불러오기 | 메모리 | 한 장 p50 (auto / 4 / 2 / 1 스레드) |
| --- | --- | --- | --- | --- |
| ConvNeXt-Tiny (exp003) | 111 MB | 0.2 s | 150 MB | 33 / 38 / **56** / 108 ms |
| CLIP ViT-L/14 | 1,216 MB | 1.8 s | 1,207 MB | 390 / 487 / **811** / 1,470 ms |
| CLIP ÷ ConvNeXt | 11배 | 8배 | 8배 | 12~15배 |
| **exp013 (서비스 후보, 12-04)** | 1,216 MB | 2.2 s | 1,223 MB | 501 / 591 / **863** / 1,575 ms |

- p95 는 p50 보다 5~20% 느림 (원본: [results/hosun-pc.csv](results/hosun-pc.csv))
- 히트맵 격자: ConvNeXt 7×7, CLIP 16×16 (CLIP 히트맵이 더 촘촘함)
- exp013 = CLIP ViT-L/14 + 중간층 피처 + 판단층 2개 평균 (PR #35). 단일 CLIP 보다 7~28% 느리고 메모리는 같음

## 해석

1. **vCPU 2개 VM 기준:** ConvNeXt 는 한 장 약 0.06초, CLIP 은 약 0.8초. 여러 명이 동시에 올리면 CLIP 은 줄을 서서 기다리는 시간이 빠르게 늘어남
2. **메모리:** CLIP 은 모델만 1.2GB. 백엔드 + 프론트(Next.js) + OS 를 합치면 **램 4GB VM 은 빠듯, 8GB 권장**. ConvNeXt 는 2~4GB VM 으로 충분
3. **정확도와의 교환 (12-04 갱신):** 서비스 후보 exp013 (PR #35) 은 CLIP ViT-L/14 기반이라 **vCPU 2개에서 한 장 약 0.86초**, 메모리 1.2GB
   - 같은 편향 제거 데이터로 학습한 ConvNeXt 결과는 아직 없음 → **속도 12~15배·메모리 8배를 낼 만큼 차이가 나는지는 그 비교가 있어야 판단 가능**
4. 지금 시점 제안: **서버는 CLIP 기준(램 8GB)으로 준비**, ConvNeXt 비교 결과가 비슷하면 작은 VM 으로 내림

## 다음

- 클라우드 VM 을 만들면 같은 스크립트로 다시 재서 `results/<VM이름>.csv` 추가
- CLIP 을 고르게 되면: INT8 양자화(크기·메모리 약 1/4)로 줄이는 실험 → 정확도 손실 확인 필요
- 전체 응답 시간·동시 요청 한계 → 부하 테스트 (`infra/loadtest/`, k6)
