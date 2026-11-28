// 백엔드 서버 연결 상태(/health)를 여러 화면이 같이 쓰는 훅
// 1. 처음 쓰는 화면이 생기면 바로 한 번 확인하고 10초마다 다시 확인 → 마지막 화면이 사라지면 멈춤
// 2. Sidebar 와 Home 이 같이 써도 요청은 한 번만 감 (결과를 이 파일 안에서 공유)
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

function check() {
  getHealth()
    .then((health) => update({ health, offline: false }))
    .catch(() => update({ health: state.health, offline: true }));
}

function update(next: HealthState) {
  state = next;
  listeners.forEach((fn) => fn());
}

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

export function useHealth(): HealthState {
  return useSyncExternalStore(subscribe, () => state, () => INITIAL);
}
