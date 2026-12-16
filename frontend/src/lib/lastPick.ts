// 첫 화면 검사 패널에서 마지막으로 고른 입수 경로를 브라우저(localStorage)에 기억하는 코드
// 1. 고를 때마다 저장 → 다음 방문 때 그 버튼이 미리 선택된 상태로 보임
// 2. accessKey.ts 와 같은 구조(subscribe/get/getServerSnapshot) → useSyncExternalStore 로 읽어서 서버 렌더와 어긋나지 않음
// 3. method(파일/링크) 칸은 남아 있지만 지금은 저장하는 곳이 없음 (setMethod 를 부르는 곳 없음) → 항상 null
import type { SourceType } from "./sources";

export type Method = "file" | "url";

export interface LastPick {
  method: Method | null;
  source: SourceType | null;
}

const KEY = "jinwi-last-pick-v1";
const EMPTY: LastPick = { method: null, source: null };
const listeners = new Set<() => void>();
let cache: LastPick | null = null;

// 마지막으로 고른 값 읽기 (한 번 읽으면 메모리에 보관, 깨졌으면 빈 값)
function read(): LastPick {
  if (cache) return cache;
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "null");
    cache = { method: v?.method ?? null, source: v?.source ?? null };
  } catch {
    cache = EMPTY;
  }
  return cache;
}

// 고른 값 저장 → 쓰는 화면들에 알림
function write(next: LastPick) {
  cache = next;
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    /* 시크릿 모드 등 저장 불가 시 메모리에만 보관 */
  }
  listeners.forEach((fn) => fn());
}

export const lastPick = {
  subscribe(fn: () => void) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },
  get: read,
  getServerSnapshot: () => EMPTY,
  setMethod(method: Method) {
    write({ ...read(), method });
  },
  setSource(source: SourceType) {
    write({ ...read(), source });
  },
};
