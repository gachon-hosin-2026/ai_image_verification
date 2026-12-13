# 실험 실행 기록 (exp018 ~ exp023)

내 PC 에서 `ml` 폴더 **옆**(예: `C:\Dev\ml_work\run_exp023.py`, `C:\Dev\ml_work\ml\...`)에 두고 돌린 스크립트입니다.
기록용으로 올립니다. 다시 돌리려면 이 파일들을 `ml` 폴더의 부모 폴더로 복사한 뒤 실행하세요.

| 파일 | 내용 |
|---|---|
| `run_exp018.py` | 공통: 검증 세트로 판단층·기준값 고르기 → 최종 MLP 학습 → 시험(한 번) → 서버용 ONNX. `--tag expNNN --only "MLP h1024 d0.3 wd1e-3"` 로 재사용 |
| `run_exp020.py` | CoReBench · Qwen-Image-Bench 받기 → 편향 제거 → 02·03·04 → run_exp018 |
| `run_exp021.py` | OpenFake test·reddit·train 추가분 받기 → 편향 제거 → 02·03·04 → run_exp018 |
| `run_exp022.py` | 팀 앱 AI 사진(team_test/app_ai_train) 추가 (02·03 은 새 사진만) |
| `run_exp023.py` | 팀 시험 폴더(team_test/realtest) 추가 → 서비스용 최종판 |

- 결과는 `_results/expNNN/summary.txt` 에 저장했고, 핵심 수치는 `reports/exp014-023_dl.md` 에 정리
- 경로(`C:\Dev\ai_image_verification\ml` 등)는 내 PC 기준이라 다른 PC 에서는 맞게 고쳐야 함
- `run_exp018.py` 는 특징을 메모리에 올린 채로 ONNX 를 만들어서 RAM 이 부족하면 4단계에서 멈출 수 있음
  → 그때는 `python scripts/06b_export_fusion.py --config configs/exp0NN_final.yaml` 를 따로 실행
