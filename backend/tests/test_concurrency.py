# 동시 분석 수 제한 (app/core/concurrency.py) 테스트
# 1. 동시에 limit 개까지만 실행, 나머지는 기다렸다가 실행
# 2. 대기 줄이 꽉 차면 503 SERVER_BUSY + Retry-After
# 3. 기다리다 취소돼도 자리·대기 수가 원래대로 돌아옴
# 4. API: 대기 줄이 꽉 찬 상태에서 분석 요청 → 503 응답 형식
from __future__ import annotations

import asyncio

import pytest

from app.core.concurrency import AnalysisSlots
from app.core.errors import AppError, ErrorCode
from app.main import app


# 1. 동시에 실행되는 수가 limit 를 넘지 않음
def test_limit_caps_running():
    async def main():
        slots = AnalysisSlots(limit=2, max_waiting=0)
        peak = 0

        async def job():
            nonlocal peak
            async with slots.hold():
                peak = max(peak, slots.running)
                await asyncio.sleep(0.01)

        await asyncio.gather(*(job() for _ in range(10)))
        return peak, slots.running, slots.waiting

    peak, running, waiting = asyncio.run(main())
    assert peak == 2
    assert running == 0 and waiting == 0


# 1. limit 0 이면 제한 없이 한꺼번에 실행
def test_zero_limit_means_no_limit():
    async def main():
        slots = AnalysisSlots(limit=0)
        started = asyncio.Event()
        count = 0

        async def job():
            nonlocal count
            async with slots.hold():
                count += 1
                if count == 5:
                    started.set()
                await started.wait()  # 5개가 동시에 들어와야 풀림 → 제한이 있으면 멈춤

        await asyncio.wait_for(asyncio.gather(*(job() for _ in range(5))), timeout=2)
        return count

    assert asyncio.run(main()) == 5


# 2. 대기 줄이 꽉 차면 SERVER_BUSY(503) + Retry-After
def test_full_queue_raises_server_busy():
    async def main():
        slots = AnalysisSlots(limit=1, max_waiting=1)
        release = asyncio.Event()

        async def job():
            async with slots.hold():
                await release.wait()

        first = asyncio.create_task(job())   # 실행 중
        await asyncio.sleep(0)
        second = asyncio.create_task(job())  # 대기 1
        await asyncio.sleep(0)
        with pytest.raises(AppError) as e:
            async with slots.hold():
                pass
        release.set()
        await asyncio.gather(first, second)
        return e.value

    err = asyncio.run(main())
    assert err.code == ErrorCode.SERVER_BUSY
    assert err.status_code == 503
    assert err.headers and err.headers["Retry-After"].isdigit()


# 3. 기다리다 취소돼도 자리·대기 수가 원래대로 돌아옴
def test_cancel_while_waiting_frees_counters():
    async def main():
        slots = AnalysisSlots(limit=1, max_waiting=0)
        release = asyncio.Event()

        async def job():
            async with slots.hold():
                await release.wait()

        first = asyncio.create_task(job())
        await asyncio.sleep(0)
        waiter = asyncio.create_task(job())
        await asyncio.sleep(0)
        assert slots.waiting == 1
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        release.set()
        await first
        # 취소 뒤에도 자리가 남아 있어야 함 → 다음 요청이 바로 들어감
        async with slots.hold():
            pass
        return slots.running, slots.waiting

    assert asyncio.run(main()) == (0, 0)


# 4. API 응답이 503 오류 형식으로 나옴
def test_api_returns_503_when_queue_full(client, auth, png_bytes):
    # 자리 0개 + 대기 줄 꽉 참 상태를 흉내 냄 → 분석 전에 바로 503
    busy = AnalysisSlots(limit=1, max_waiting=1)
    busy._sem._value = 0  # 실행 중 1개
    busy.waiting = 1      # 대기 1개
    old = app.state.analysis_slots
    app.state.analysis_slots = busy
    try:
        r = client.post("/api/v1/analyze/image", headers=auth, files={"file": ("a.png", png_bytes, "image/png")})
    finally:
        app.state.analysis_slots = old
    assert r.status_code == 503
    body = r.json()
    assert body["error_code"] == "SERVER_BUSY"
    assert "다시 시도" in body["message"]
    assert r.headers["Retry-After"].isdigit()
