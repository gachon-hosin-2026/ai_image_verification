// 백엔드 API 응답 형식 (backend/app/schemas/analysis.py 와 1:1 대응)
// 1. 백엔드 스키마가 바뀌면 여기도 같이 바꿔야 함. 안 바꾸면 화면에서 값이 비어 보임

export type Grade =
  | "SAFE_LIKELY_REAL"
  | "CAUTION_EDITED_OR_RECOMPRESSED"
  | "WARNING_AI_SUSPECTED"
  | "DANGER_HIGHLY_LIKELY_AI";

export type Scope = "LIKELY_AUTHENTIC" | "LOCAL_EDIT_SUSPECTED" | "GLOBAL_AI_GENERATED";

// 피드백 설문 선택지 (backend schemas 의 UserLabel, Generator, ResultCheck 와 같은 값)
// 1. UserLabel: 이미지 종류. CORRECT("판정이 맞아요")는 예전 버튼 값이라 남겨 둠 (새 설문은 쓰지 않음)
export type UserLabel = "REAL" | "AI" | "CORRECT" | "EDITED" | "UNKNOWN";
export type Generator = "CHATGPT" | "GEMINI" | "OTHER" | "UNKNOWN";
export type ResultCheck = "RIGHT" | "WRONG" | "UNSURE";

// 피드백 API 응답
// 1. saved_for_training: 사진까지 학습 데이터 폴더로 복사됐는지
export interface FeedbackResult {
  feedback_id: number;
  analysis_id: string;
  status: string;
  saved_for_training: boolean;
}

export interface Metrics {
  dl_human_prob: number;
  fft_hf_ratio: number;
  fft_slope: number;
  ela_mean: number;
  ela_std: number;
  ela_top5_concentration: number;
  meta_status_code: number;
}

export interface BreakdownItem {
  factor: string;
  delta: number;
  detail: string;
}

export interface AnalysisResult {
  analysis_id: string;
  cached: boolean;
  authenticity_score: number; // 높을수록 실사, 낮을수록 AI
  grade: Grade;
  manipulation_scope: Scope;
  latency_ms: number;
  metrics: Metrics;
  breakdown: BreakdownItem[];
  visual_artifacts: {
    original_url: string;
    gradcam_url: string;
    ela_url: string;
    // ELA 의심 영역 지도 (화면 표시 전용) → JPEG 원본이고 칠할 곳이 있어서 서버가 만들었을 때만 있음
    // 예전 서버·예전 기록(히스토리)에는 키 자체가 없을 수 있어서 선택 칸
    ghost_url?: string | null;
  };
}

export interface RecompressResult {
  analysis_id: string;
  original_score: number;
  recompressed_score: number;
  score_diff: number;
  original: AnalysisResult;
  recompressed: AnalysisResult;
}

// 서버 상태 (/health)
// 1. stages: 분석 단계별 준비 여부 (dl 딥러닝 · fft · ela · exif) → false 인 단계는 화면에서 "기능 구현 안됨" 으로 가림
// 2. 예전 서버는 stages 를 보내지 않음 → 없으면 전부 준비됨으로 간주 (lib/stages.ts 의 stageReady)
export interface Health {
  status: string;
  mode: "mock" | "production";
  version: string;
  stages?: { dl: boolean; fft: boolean; ela: boolean; exif: boolean };
}

// 분석 단계 이름 (Health.stages 의 키)
export type StageKey = keyof NonNullable<Health["stages"]>;

// 첫 화면 "이 사진은 안전할까요?" 예시 (GET /api/v1/showcase)
// 1. 팀이 고른 예전 분석 결과
export interface ShowcaseItem {
  analysis_id: string;
  authenticity_score: number;
  grade: Grade;
  manipulation_scope: Scope;
  image_url: string; // 서버가 만든 작은 미리보기 (원본 아님)
}
