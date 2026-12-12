// 백엔드 서버 연결 상태(/health)를 여러 화면이 같이 쓰는 훅
// 1. 처음 쓰는 화면이 생기면 바로 한 번 확인하고 10초마다 다시 확인 → 마지막 화면이 사라지면 멈춤
// 2. 머리 줄(Header)과 Home 이 같이 써도 요청은 한 번만 감 (결과를 이 파일 안에서 공유)
// 3. 돌려주는 값: health(서버 정보, 확인 전엔 null), offline(연결 실패면 true)
"use client";

import { useSyncExternalStore } from "react";
import { getHealth } from "./api";
import type { Health } from "./types";

interface HealthState {
  health: Health | null;
  offline: boolean;
}

const INITIAL: HealthState = { health: null, offline: false };
const listeners = new Set<() => void>();
let state: HealthState = INITIAL;
let timer: ReturnType<typeof setInterval> | null = null;

// /health 한 번 확인 → 실패하면 마지막 서버 정보는 두고 offline 만 표시
function check() {
  getHealth()
    .then((health) => update({ health, offline: false }))
    .catch(() => update({ health: state.health, offline: true }));
}

// 상태 바꾸고 쓰는 화면들에 알림
function update(next: HealthState) {
  state = next;
  listeners.forEach((fn) => fn());
}

// 화면 등록 (첫 화면이면 확인 시작) → 돌려준 함수로 해제 (마지막 화면이면 멈춤)
function subscribe(fn: () => void) {
  listeners.add(fn);
  if (!timer) {
    check();
    timer = setInterval(check, 10_000);
  }
  return () => {
    listeners.delete(fn);
    if (listeners.size === 0 && timer) {
      clearInterval(timer);
      timer = null;
    }
  };
}

// 화면에서 쓰는 훅: 서버 상태를 돌려줌 (서버 렌더 때는 확인 전 상태)
export function useHealth(): HealthState {
  return useSyncExternalStore(subscribe, () => state, () => INITIAL);
}
