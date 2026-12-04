import asyncio, time

import pytest

from qa_lab.service.voice import transcribe_hedged


class Stub:
    """Each call takes the next delay in the list (seconds); then returns a word or raises."""
    def __init__(self, plan):
        self.plan = list(plan); self.calls = 0; self.cancelled = 0

    async def transcribe(self, pcm, hint=""):
        delay, result = self.plan[self.calls]; self.calls += 1
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if isinstance(result, Exception): raise result
        return result


def run(coro): return asyncio.run(coro)


def test_a_fast_call_is_made_once():
    stt = Stub([(0.01, "안녕")])
    assert run(transcribe_hedged(stt, b"", "", hedge_s=0.3)) == "안녕"
    assert stt.calls == 1


def test_a_slow_call_is_overtaken_by_the_second_one():
    stt = Stub([(3.0, "느림"), (0.05, "빠름")])
    t0 = time.monotonic()
    assert run(transcribe_hedged(stt, b"", "", hedge_s=0.2)) == "빠름"
    assert time.monotonic() - t0 < 1.0 and stt.calls == 2


def test_the_slow_call_still_wins_when_the_second_is_slower():
    stt = Stub([(0.5, "첫째"), (3.0, "둘째")])
    assert run(transcribe_hedged(stt, b"", "", hedge_s=0.2)) == "첫째"
    assert stt.cancelled == 1                                          # the duplicate is not left running


def test_a_failed_first_call_falls_back_to_the_second():
    stt = Stub([(0.5, RuntimeError("boom")), (0.3, "둘째")])
    assert run(transcribe_hedged(stt, b"", "", hedge_s=0.2)) == "둘째"


def test_when_both_fail_the_error_is_raised():
    stt = Stub([(0.3, RuntimeError("a")), (0.1, RuntimeError("b"))])
    with pytest.raises(RuntimeError):
        run(transcribe_hedged(stt, b"", "", hedge_s=0.2))
