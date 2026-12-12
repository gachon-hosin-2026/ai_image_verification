// 시안 비교용 예시 결과 (데모 사진을 실제 모드로 분석한 응답. '주의'만 홍학 결과에 수치를 바꿔 넣은 예시)
// 1. 사진 파일은 들어 있지 않음. 이미지는 로컬 백엔드에 저장된 주소(/static/...)로만 불러옴
// 2. 시안을 고르면 preview 폴더와 같이 지울 것 (저장소에 올리지 않음)
import type { AnalysisResult } from "@/lib/types";

export type Sample = { id: string; label: string; name: string; result: AnalysisResult };

export const SAMPLES: Sample[] = [
  {
    "id": "safe",
    "label": "안전",
    "name": "실제 카메라 사진 (거북이)",
    "result": {
      "analysis_id": "04d84821-3c81-4825-9926-79f9d39907fc",
      "cached": true,
      "authenticity_score": 100,
      "grade": "SAFE_LIKELY_REAL",
      "manipulation_scope": "LIKELY_AUTHENTIC",
      "latency_ms": 720,
      "metrics": {
        "dl_human_prob": 0.9995,
        "fft_hf_ratio": 0.0010654752416897966,
        "fft_slope": -2.8690076387221133,
        "ela_mean": 0.27034473920287067,
        "ela_std": 0.5363136729975324,
        "ela_top5_concentration": 0.29904558718898766,
        "meta_status_code": 1
      },
      "breakdown": [
        {
          "factor": "딥러닝 시각 패턴 분석",
          "delta": 0,
          "detail": "실사 사진의 시각 패턴과 일치 (AI 생성 흔적 거의 없음) · 실사 확률 100%"
        },
        {
          "factor": "FFT 고주파 스펙트럼",
          "delta": 0,
          "detail": "고주파 비율·기울기 수치만 표시, 넓은 사진 시험에서 AI 구분력이 낮아 판정하지 않음 (참고, 점수 미반영)"
        },
        {
          "factor": "ELA 압축 잔차",
          "delta": 0,
          "detail": "압축 잔차가 고르게 분포 (특이점 없음) (참고, 조작 범위 판정에 사용)"
        },
        {
          "factor": "EXIF 메타데이터",
          "delta": 0,
          "detail": "카메라 촬영 정보 확인 (SONY DSC-H7) (원래 +5점, 점수 범위 0~100 이라 +0점만 반영)"
        }
      ],
      "visual_artifacts": {
        "original_url": "/static/results/04d84821-3c81-4825-9926-79f9d39907fc_orig.jpg",
        "gradcam_url": "/static/results/04d84821-3c81-4825-9926-79f9d39907fc_gradcam.png",
        "ela_url": "/static/results/04d84821-3c81-4825-9926-79f9d39907fc_ela.png",
        "ghost_url": "/static/results/04d84821-3c81-4825-9926-79f9d39907fc_ghost.jpg"
      }
    }
  },
  {
    "id": "caution",
    "label": "주의",
    "name": "실제 사진 + 예시 수치 (홍학)",
    "result": {
      "analysis_id": "sample-caution",
      "cached": false,
      "authenticity_score": 68,
      "grade": "CAUTION_EDITED_OR_RECOMPRESSED",
      "manipulation_scope": "LOCAL_EDIT_SUSPECTED",
      "latency_ms": 2309,
      "metrics": {
        "dl_human_prob": 0.68,
        "fft_hf_ratio": 0.003467176646277039,
        "fft_slope": -3.007663934355149,
        "ela_mean": 0.6047655741373698,
        "ela_std": 0.7418655582428108,
        "ela_top5_concentration": 0.12087007340447564,
        "meta_status_code": 0
      },
      "breakdown": [
        {
          "factor": "딥러닝 시각 패턴 분석",
          "delta": 0,
          "detail": "실사 사진의 시각 패턴과 일치 (AI 생성 흔적 거의 없음) · 실사 확률 100%"
        },
        {
          "factor": "FFT 고주파 스펙트럼",
          "delta": 0,
          "detail": "고주파 비율·기울기 수치만 표시, 넓은 사진 시험에서 AI 구분력이 낮아 판정하지 않음 (참고, 점수 미반영)"
        },
        {
          "factor": "ELA 압축 잔차",
          "delta": 0,
          "detail": "압축 잔차가 고르게 분포 (특이점 없음) (참고, 조작 범위 판정에 사용)"
        },
        {
          "factor": "EXIF 메타데이터",
          "delta": 0,
          "detail": "정보 없음 (SNS 재압축 가능성으로 중립 처리)"
        }
      ],
      "visual_artifacts": {
        "original_url": "/static/results/2ba5c448-32ca-43d3-98d6-e48a68bd3ff5_orig.jpg",
        "gradcam_url": "/static/results/2ba5c448-32ca-43d3-98d6-e48a68bd3ff5_gradcam.png",
        "ela_url": "/static/results/2ba5c448-32ca-43d3-98d6-e48a68bd3ff5_ela.png",
        "ghost_url": "/static/results/2ba5c448-32ca-43d3-98d6-e48a68bd3ff5_ghost.jpg"
      }
    }
  },
  {
    "id": "warning",
    "label": "경고",
    "name": "GPT 이미지 (항구)",
    "result": {
      "analysis_id": "af046e09-bfa7-4c5b-85ed-508acef9af39",
      "cached": true,
      "authenticity_score": 33,
      "grade": "WARNING_AI_SUSPECTED",
      "manipulation_scope": "GLOBAL_AI_GENERATED",
      "latency_ms": 78,
      "metrics": {
        "dl_human_prob": 0.4806,
        "fft_hf_ratio": 0.004705944250822848,
        "fft_slope": -2.6708987142238576,
        "ela_mean": 1.6993757883707683,
        "ela_std": 1.4275276358555467,
        "ela_top5_concentration": 0.07438753233365525,
        "meta_status_code": -1
      },
      "breakdown": [
        {
          "factor": "딥러닝 시각 패턴 분석",
          "delta": -52,
          "detail": "AI 생성 이미지에서 자주 보이는 시각 패턴 감지 · 실사 확률 48%"
        },
        {
          "factor": "FFT 고주파 스펙트럼",
          "delta": 0,
          "detail": "고주파 비율·기울기 수치만 표시, 넓은 사진 시험에서 AI 구분력이 낮아 판정하지 않음 (참고, 점수 미반영)"
        },
        {
          "factor": "ELA 압축 잔차",
          "delta": 0,
          "detail": "무손실 원본(PNG/WEBP)이라 압축 잔차는 참고용 (참고, 조작 범위 판정에 사용)"
        },
        {
          "factor": "EXIF 메타데이터",
          "delta": -15,
          "detail": "C2PA 서명: AI 생성 이미지로 표시됨 (OpenAI)"
        }
      ],
      "visual_artifacts": {
        "original_url": "/static/results/af046e09-bfa7-4c5b-85ed-508acef9af39_orig.png",
        "gradcam_url": "/static/results/af046e09-bfa7-4c5b-85ed-508acef9af39_gradcam.png",
        "ela_url": "/static/results/af046e09-bfa7-4c5b-85ed-508acef9af39_ela.png",
        "ghost_url": null
      }
    }
  },
  {
    "id": "danger",
    "label": "위험",
    "name": "GPT 이미지 (사자)",
    "result": {
      "analysis_id": "49a28233-0a6a-4256-a12f-4c14e7360b1a",
      "cached": true,
      "authenticity_score": 0,
      "grade": "DANGER_HIGHLY_LIKELY_AI",
      "manipulation_scope": "GLOBAL_AI_GENERATED",
      "latency_ms": 78,
      "metrics": {
        "dl_human_prob": 0.0001,
        "fft_hf_ratio": 0.0049316868888595695,
        "fft_slope": -2.74485657403269,
        "ela_mean": 1.2991097768147786,
        "ela_std": 1.3004234488758437,
        "ela_top5_concentration": 0.20930230038090825,
        "meta_status_code": -1
      },
      "breakdown": [
        {
          "factor": "딥러닝 시각 패턴 분석",
          "delta": -100,
          "detail": "AI 생성 이미지 특유의 시각 패턴이 강하게 감지됨 · 실사 확률 0%"
        },
        {
          "factor": "FFT 고주파 스펙트럼",
          "delta": 0,
          "detail": "고주파 비율·기울기 수치만 표시, 넓은 사진 시험에서 AI 구분력이 낮아 판정하지 않음 (참고, 점수 미반영)"
        },
        {
          "factor": "ELA 압축 잔차",
          "delta": 0,
          "detail": "무손실 원본(PNG/WEBP)이라 압축 잔차는 참고용 (참고, 조작 범위 판정에 사용)"
        },
        {
          "factor": "EXIF 메타데이터",
          "delta": 0,
          "detail": "C2PA 서명: AI 생성 이미지로 표시됨 (OpenAI) (원래 -15점, 점수 범위 0~100 이라 +0점만 반영)"
        }
      ],
      "visual_artifacts": {
        "original_url": "/static/results/49a28233-0a6a-4256-a12f-4c14e7360b1a_orig.png",
        "gradcam_url": "/static/results/49a28233-0a6a-4256-a12f-4c14e7360b1a_gradcam.png",
        "ela_url": "/static/results/49a28233-0a6a-4256-a12f-4c14e7360b1a_ela.png",
        "ghost_url": null
      }
    }
  }
];
