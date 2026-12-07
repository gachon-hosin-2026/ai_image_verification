# 동시 분석 수 제한 (부하 테스트 결과: infra/loadtest/README.md)
# 1. 분석은 CPU 를 많이 쓰고, 동시 요청 1개당 메모리가 약 100MB 늘어남
#    → 제한이 없으면 사람이 몰릴 때 스레드풀(최대 40개)만큼 동시에 돌아 메모리가 계속 늘어남
# 2. 동시에 limit 개만 분석하고, 나머지는 줄 서서 기다림 → 처리량은 거의 같고 메모리 상한이 생김
# 3. 기다리는 요청이 max_waiting 개를 넘으면 바로 503 SERVER_BUSY + Retry-After
#    → 업로드 본문을 들고 기다리는 요청이 끝없이 쌓이지 않게 함
# 4. limit 0 = 제한 없음 (예전 동작), max_waiting 0 = 대기 줄 길이 제한 없음
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator

from app.core.errors import AppError, ErrorCode

BUSY_RETRY_AFTER_SEC = 5


# 동시 분석 자리 관리 (실행 중·대기 중 수를 셈)
class AnalysisSlots:
    # limit·max_waiting 이 음수면 0(제한 없음)으로 맞춤
    def __init__(self, limit: int, max_waiting: int = 0):
        self.limit = max(0, limit)
        self.max_waiting = max(0, max_waiting)
        self.running = 0
        self.waiting = 0
        # 서버 시작(lifespan) 때 만듦 → 요청을 처리하는 이벤트 루프와 같은 루프에서 씀
        self._sem = asyncio.Semaphore(self.limit) if self.limit else None

    # 분석 1건 동안 자리 하나를 차지
    # 1. 자리가 없고 대기 줄도 꽉 차면 → 바로 503
    # 2. 아니면 자리가 날 때까지 기다렸다가 실행 → 끝나면 자리 반납
    @asynccontextmanager
    async def hold(self) -> AsyncIterator[None]:
        if self._sem is None:
            yield
            return
        if self._sem.locked() and self.max_waiting and self.waiting >= self.max_waiting:
            raise AppError(
                f"지금 분석 요청이 많습니다. {BUSY_RETRY_AFTER_SEC}초 후에 다시 시도하세요.",
                code=ErrorCode.SERVER_BUSY,
                headers={"Retry-After": str(BUSY_RETRY_AFTER_SEC)},
            )
        self.waiting += 1
        try:
            await self._sem.acquire()  # 사용자가 기다리다 연결을 끊으면 여기서 취소됨 → 자리를 차지하지 않음
        finally:
            self.waiting -= 1
        self.running += 1
        try:
            yield
        finally:
            self.running -= 1
            self._sem.release()
