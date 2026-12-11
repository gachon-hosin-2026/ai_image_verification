// 최근 분석 기록을 브라우저(localStorage)에 저장하는 코드
// 1. 최대 30건까지 최신순으로 보관. 그래서 새로고침해도 '분석 기록' 화면에 남아 있음
// 2. 브라우저마다 따로 저장됨 (팀원끼리 공유 안 됨)
// 3. 사진 출처(source_type)도 같이 저장. 예전에 저장된 기록에는 없을 수 있어 선택 항목(?)으로 둠 → 없으면 화면에서 생략
// 4. 분석한 때의 서버 모드(mode)도 같이 저장 → 공용 서버를 실제 모드로 바꾼 뒤에도 Mock 때 기록은 "(임시)" 로 보임
//    → 예전 기록에는 mode 가 없음 → 내역서 형식으로 정함 (localStorage 형식·키는 그대로라 예전 기록도 읽힘)
// 5. 넣는 방식(method: file / url)도 같이 저장 → 결과 화면 피드백 카드가 파일로 올린 사진일 때만 학습 데이터 동의 칸을 보여줌
//    → 예전 기록에는 없음 → 동의 칸을 숨기고 설문만 받음
// TODO: 백엔드에 GET /api/v1/analyses 목록 API 가 생기면 이 파일 대신 서버 기록을 불러오도록 교체
import type { SourceType } from "./sources";
import { isDlMode } from "./breakdown";
import type { Method } from "./lastPick";
import type { AnalysisResult, Health } from "./types";

export interface HistoryItem {
  result: AnalysisResult;
  source: string; // 파일 이름 또는 URL
  source_type?: SourceType; // 2단계에서 고른 사진 출처
  mode?: Health["mode"]; // 분석한 때의 서버 모드 (예전 기록엔 없음 → recordMock 이 내역서 형식으로 정함)
  method?: Method; // 넣는 방식 (file / url). 예전 기록엔 없음
  at: number;
}

const KEY = "jinwi-history-v1";
const MAX = 30;
const EMPTY: HistoryItem[] = [];
let cache: HistoryItem[] | null = null;
const listeners = new Set<() => void>();

// 저장된 기록 읽기 (한 번 읽으면 메모리에 보관, 깨졌으면 빈 목록)
function read(): HistoryItem[] {
  if (cache) return cache;
  try {
    cache = JSON.parse(localStorage.getItem(KEY) ?? "[]");
  } catch {
    cache = [];
  }
  return cache ?? EMPTY;
}

// 기록 저장 → 기록을 쓰는 화면들에 알림
function write(items: HistoryItem[]) {
  cache = items;
  try {
    localStorage.setItem(KEY, JSON.stringify(items));
  } catch {
    /* 저장 공간 부족·시크릿 모드 등은 무시 (메모리에는 남음) */
  }
  listeners.forEach((fn) => fn());
}

// 기록이 Mock(임시) 결과인지
// 1. 모드가 저장돼 있으면 그 모드 그대로
// 2. 모드가 없는 예전 기록은 내역서 형식으로 정함 → 실제 모드 내역서(FFT·ELA 가 "(참고, …)", lib/breakdown.ts 의 isDlMode)면 실제, 아니면 임시
//    → 이번 변경 전에 실제 모드로 분석한 기록도 진짜 판정 색으로 보이고, Mock 기록(38점 등)은 계속 "(임시)"
export function recordMock(h: Pick<HistoryItem, "mode" | "result">): boolean {
  return h.mode ? h.mode !== "production" : !isDlMode(h.result.breakdown);
}

export const history = {
  subscribe(fn: () => void) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },
  getSnapshot: read,
  getServerSnapshot: () => EMPTY,
  add(result: AnalysisResult, source: string, sourceType: SourceType | undefined, mode: Health["mode"], method: Method) {
    const rest = read().filter((h) => h.result.analysis_id !== result.analysis_id);
    write([{ result, source, source_type: sourceType, mode, method, at: Date.now() }, ...rest].slice(0, MAX));
  },
  clear() {
    write([]);
  },
};
