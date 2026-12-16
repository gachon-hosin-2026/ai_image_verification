// 백엔드 서버와 통신하는 코드
// 1. 기본은 같은 주소로 요청 (예: /api/v1/...). Next 서버가 next.config.ts 의 프록시로 백엔드에 전달함
//    그래서 공용 서버든 개인 개발 서버든 프론트 코드는 그대로 두면 됨
// 2. 특별히 다른 주소의 백엔드를 브라우저가 직접 부르게 하려면 .env.local 에 NEXT_PUBLIC_API_BASE=주소 (보통은 쓰지 않음)
// 3. 서버가 보낸 한국어 오류 메시지(message → 없으면 detail)를 그대로 Error 로 던짐. 화면은 그 메시지를 보여주기만 하면 됨
//    → 지금 백엔드는 {error_code, message} 로 보냄. detail 은 예전 형식({detail}) 서버를 위해 남겨 둠
//    → 429(요청 너무 많음)는 Retry-After 헤더로 "N초 후 다시" 안내 (헤더가 없으면 "잠시 후")
//    → 503 SERVER_BUSY(동시 분석 대기 줄이 꽉 참)도 같은 방식으로 "N초 후 다시" 안내 → 화면의 [다시 시도] 가 그대로 붙음
//    → 503 MODEL_NOT_READY 등 나머지는 서버 문구 그대로
// 4. 저장된 접근 키를 모든 요청에 X-Access-Key 헤더로 붙임. 401 이면 AuthError 로 구분해서 던짐
import { accessKey } from "./accessKey";
import type { SourceType } from "./sources";
import type { AnalysisResult, FeedbackResult, Generator, Health, RecompressResult, ResultCheck, ShowcaseItem, UserLabel } from "./types";

export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE ?? "").replace(/\/$/, "");

// 백엔드가 주는 /static/... 상대 경로를 실제 요청 주소로 바꿈 (기본은 같은 주소라 그대로 사용)
export function assetUrl(path: string): string {
  return path.startsWith("http") ? path : `${API_BASE}${path}`;
}

// 접근 키 문제(401)를 다른 오류와 구분하기 위한 오류 종류
export class AuthError extends Error {}

// 백엔드 요청 공통 처리
// 1. 접근 키 헤더 붙여서 요청 → 연결 실패·오류 응답이면 한국어 문구로 Error 를 던짐
// 2. 성공하면 JSON 본문을 그대로 돌려줌
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  const key = accessKey.get();
  if (key) headers.set("X-Access-Key", key);

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch {
    throw new Error("서버에 연결할 수 없습니다. 백엔드 서버가 켜져 있는지 확인하세요.");
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    if (res.status === 429) throw new Error(tooManyMessage(res.headers.get("Retry-After")));
    if (res.status === 503 && errorCode(body) === "SERVER_BUSY") throw new Error(busyMessage(res.headers.get("Retry-After")));
    const message = errorMessage(body) ?? `요청 실패 (HTTP ${res.status})`;
    if (res.status === 401) throw new AuthError(message);
    throw new Error(message);
  }
  return body as T;
}

// 서버 오류 본문에서 보여줄 문구 꺼내기
// 1. message → detail 순서로 첫 번째 글자 값을 씀 → 지금 형식({error_code, message})과 예전 형식({detail}) 둘 다 지원
// 2. 둘 다 없거나 글자가 아니면 null → 호출한 쪽이 "요청 실패 (HTTP n)" 으로 대신함
function errorMessage(body: unknown): string | null {
  if (!body || typeof body !== "object") return null;
  const { message, detail } = body as { message?: unknown; detail?: unknown };
  if (typeof message === "string" && message) return message;
  if (typeof detail === "string" && detail) return detail;
  return null;
}

// 서버 오류 본문에서 오류 코드 꺼내기 ({error_code, message} 형식일 때만, 아니면 null)
function errorCode(body: unknown): string | null {
  if (!body || typeof body !== "object") return null;
  const { error_code } = body as { error_code?: unknown };
  return typeof error_code === "string" ? error_code : null;
}

// Retry-After 헤더 → "N초 후" / "잠시 후"
// 1. 초 단위 숫자면 "N초 후", 없거나 이상하면 "잠시 후" → 사용자가 언제 다시 할지 알 수 있음
function retryWhen(retryAfter: string | null): string {
  const seconds = retryAfter ? Number.parseInt(retryAfter, 10) : NaN;
  return Number.isFinite(seconds) && seconds > 0 ? `${seconds}초 후` : "잠시 후";
}

// 429(요청 너무 많음) 안내 문구
function tooManyMessage(retryAfter: string | null): string {
  return `요청이 많습니다. ${retryWhen(retryAfter)} 다시 시도해 주세요.`;
}

// 503 SERVER_BUSY(분석 대기 줄이 꽉 참) 안내 문구
// 1. 429 와 구분되게 "분석 요청" 이라고 씀 → 내 요청이 너무 잦은 게 아니라 서버가 바쁜 것임을 알 수 있음
function busyMessage(retryAfter: string | null): string {
  return `지금 분석 요청이 많습니다. ${retryWhen(retryAfter)} 다시 시도해 주세요.`;
}

// JSON 본문 POST 요청 설정
const json = (data: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data),
});

// 서버 상태 확인 (/health)
export function getHealth() {
  return request<Health>("/health");
}

// 첫 화면 예시 목록 (접근 키 없이 열림, 서버에 목록이 없으면 빈 배열)
export function getShowcase() {
  return request<{ items: ShowcaseItem[] }>("/api/v1/showcase").then((r) => r.items);
}

// 이미지 파일 분석 요청
// 학습 데이터 동의는 결과 화면 피드백 카드에서 받음 (sendFeedback) → 분석 요청에는 보내지 않음
// file 은 사용자가 올린 원본 그대로 보냄 (리사이즈·재인코딩 금지: 백엔드가 원본 픽셀을 분석해야 함)
// TODO: 백엔드에 source_type 필드가 생기면 analyzeImage, analyzeUrl 에 같이 보내기 (지금은 피드백의 route 로만 저장, lib/sources.ts)
export function analyzeImage(file: File) {
  const form = new FormData();
  form.append("file", file);
  return request<AnalysisResult>("/api/v1/analyze/image", { method: "POST", body: form });
}

// URL 분석 요청
export function analyzeUrl(url: string) {
  return request<AnalysisResult>("/api/v1/analyze/url", json({ url }));
}

// 검사번호로 예전 분석 결과 불러오기 (다시 분석하지 않고 서버에 저장된 결과를 그대로 받음)
// 1. 검사번호가 UUID 형식이 아니면 서버에 묻지 않고 바로 오류
export function getAnalysis(analysisId: string) {
  const id = analysisId.trim().toLowerCase();
  if (!UUID.test(id)) return Promise.reject(new Error("검사번호 형식이 아니에요. 리포트에 적힌 검사번호를 그대로 붙여넣어 주세요."));
  return request<AnalysisResult>(`/api/v1/analysis/${id}`);
}

export const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

// SNS 재압축 테스트 요청
export function recompressTest(analysisId: string) {
  return request<RecompressResult>("/api/v1/analyze/recompress-test", json({ analysis_id: analysisId }));
}

// 피드백 설문 답 (FeedbackCard → sendFeedback)
// 1. route: 검사 패널에서 고른 입수 경로 (lib/sources.ts 값 그대로)
// 2. trainConsent: 이 사진을 학습 데이터로 보내는 데 동의했는지 (파일로 올린 사진만 true)
export interface FeedbackInput {
  label: UserLabel;
  generator?: Generator;
  route?: SourceType;
  resultCheck: ResultCheck;
  comment?: string;
  trainConsent: boolean;
}

// 사용자 피드백(설문) 보내기 → 응답의 saved_for_training 으로 사진까지 저장됐는지 알 수 있음
export function sendFeedback(analysisId: string, f: FeedbackInput) {
  return request<FeedbackResult>(
    "/api/v1/feedback",
    json({
      analysis_id: analysisId,
      user_label: f.label,
      generator: f.generator,
      route: f.route,
      result_check: f.resultCheck,
      comment: f.comment,
      train_consent: f.trainConsent,
    }),
  );
}
