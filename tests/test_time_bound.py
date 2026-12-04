"""The two structural parts of "next question within 1.5 s of 'answer done'". No speech or language model is used."""
import asyncio, numpy as np
from qa_lab.cases.runtime import VoiceRuntime, FORCE_CHUNK_S, SR
from qa_lab.core.engine import QAEngine
from qa_lab.core.llm import ScriptedLLM
from qa_lab.contracts import Question, Action, Requirement

class FakeVAD:
    def __init__(self): self.first = True
    def feed(self, frame):
        if self.first: self.first = False; return "start"
        return None                                          # the speaker never pauses
    def reset(self): self.first = True
class FakeSTT:
    def __init__(self): self.lengths = []
    def transcribe(self, a): self.lengths.append(len(a) / SR); return "말"

def test_speech_without_pauses_is_still_cut_so_the_tail_stays_short():
    async def run():
        stt = FakeSTT(); eng = QAEngine(ScriptedLLM(), [], strategy="two_track", interjection="off")
        rt = VoiceRuntime(eng, FakeVAD(), stt, None, turn_mode="manual", enable_interjection=False)
        rng = np.random.default_rng(1)
        for _ in range(int(40 * SR / 512)): await rt.feed(rng.normal(0, .05, 512).astype(np.float32))
        await asyncio.gather(*rt.chunk_tasks)
        left = (sum(len(b) for b in rt.buf) - rt.cut) / SR
        return stt.lengths, left
    lengths, left = asyncio.run(run())
    assert len(lengths) >= 5 and max(lengths) <= FORCE_CHUNK_S + 0.1 and left <= FORCE_CHUNK_S + 0.1

def test_a_live_session_never_calls_the_model_after_answer_done():
    async def run(prepared):
        llm = ScriptedLLM(); eng = QAEngine(llm, [Requirement("R1", "상담 접수 시간은 평일 09시부터 18시까지로 한다.", 2)], strategy="two_track", interjection="off")
        eng.keep_going = True; eng.cur = Question("접수 방식은 무엇인가요?", Action.DEEPEN, None, 1.0, "x", ""); eng.asked_texts = [eng.cur.text]
        if prepared: eng.queue.add(Question("환불 기준은 어떻게 정하셨나요?", Action.SWITCH, None, .5, "bank", ""))
        ans = "접수는 전화와 방문으로 받고 담당자가 확인한 뒤 처리합니다"
        out = ""
        async for _, tok in eng.plan_and_stream(ans, eng.fast_assess(ans), forced_action=Action.DEEPEN, verdict={"verdict": "맞음"}): out += tok
        return out, llm.calls
    for prepared in (True, False):
        out, calls = asyncio.run(run(prepared))
        assert out.strip() and calls == []
