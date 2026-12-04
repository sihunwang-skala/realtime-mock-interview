"""Repair of wrongly heard words in an answer: only clear recognition errors, never a number or a negation, raw text always kept."""
import asyncio
from qa_lab.core import stt_fix as F
from qa_lab.core import qa_report as R

RAW = "근거가 없으면 비슷하지 않고 삼단계에 연결하겠습니다. 상담사 두 명이 매주 두 시간 검토하고 점검률 90% 이상인 항목만 확대합니다."
GOOD = "근거가 없으면 추측하지 않고 상담사에게 연결하겠습니다. 상담사 두 명이 매주 두 시간 검토하고 정답률 90% 이상인 항목만 확대합니다."

def test_each_repair_is_checked_alone_numbers_negations_and_invented_text_never_get_through():
    assert F.safe_change("점검률", "정답률") and F.safe_change("삼단계에", "상담사에게") and F.safe_change("한빛씨", "한빛시")
    assert not F.safe_change("점검률 90%", "정답률 80%")                 # a number changed
    assert not F.safe_change("추측하지 않고", "추측하고")                  # a negation dropped
    assert not F.safe_change("삼단계에", "SFR-002에")                    # a new figure and Latin text
    assert not F.safe_change("정화소는", "정화소는 문서를 대조하는 상담사 담당자는")  # far longer: invented content
    out = F.apply_changes(RAW, [{"from": "비슷하지 않고 삼단계에", "to": "추측하지 않고 상담사에게"}, {"from": "점검률 90%", "to": "정답률 80%"}, {"from": "없는 구절", "to": "아무 말"}])
    assert out == RAW.replace("비슷하지 않고 삼단계에", "추측하지 않고 상담사에게") and "90%" in out          # the safe one applied, the others skipped

def test_the_repair_is_added_next_to_the_raw_text_and_a_failed_call_changes_nothing():
    item = {"question": "근거가 없을 때 어떻게 하십니까?", "answer": RAW}
    async def ask(system, user):
        assert "[받아쓴 글]" in user and "정답률" in user                       # the documents' own term is in front of the model
        return {"changes": [{"from": "비슷하지 않고 삼단계에", "to": "추측하지 않고 상담사에게"}, {"from": "점검률", "to": "정답률"}], "uncertain": ["삼단계에"]}
    asyncio.run(F.fix_answer(ask, item, "근거가 없으면 상담사에게 연결합니다. 정답률 90% 이상인 항목만 확대합니다.", ["정답률", "상담사"]))
    assert item["answer"] == RAW and item["answer_fixed"] == GOOD and item["stt_uncertain"] == ["삼단계에"]
    broken = {"question": "q", "answer": RAW}
    async def down(system, user): raise RuntimeError("down")
    asyncio.run(F.fix_answer(down, broken, "", [])); assert "answer_fixed" not in broken
    unsafe = {"question": "q", "answer": RAW}
    async def bad(system, user): return {"changes": [{"from": "점검률 90%", "to": "정답률 80%"}], "uncertain": []}
    asyncio.run(F.fix_answer(bad, unsafe, "", [])); assert "answer_fixed" not in unsafe

def test_grading_reads_the_repaired_text_and_is_told_which_parts_are_unsure_and_the_view_keeps_both():
    seen = {}
    async def ask(system, user):
        seen["user"] = user; return {"verdict": "맞음", "good": "좋아요.", "improve": "", "better_answer": "", "proposal_gap": "", "quotes": []}
    item = {"question": "근거가 없을 때?", "answer": RAW, "answer_fixed": GOOD, "stt_uncertain": ["삼단계에"], "evaluator": "business", "kind": "question", "source": "", "seconds": 5, "interrupted": None, "interrupt_kind": None, "unfinished": False, "stt_failed": False, "asked_at": None, "ended_at": None, "lens": None}
    item["grade"] = asyncio.run(R.grade(ask, item, "", "상담사에게 연결", "", ""))
    assert "추측하지 않고 상담사에게" in seen["user"] and "삼단계에" in seen["user"] and "감점하지 않는다" in seen["user"]
    view = R.build([item])["sets"][0]["items"][0]
    assert view["answer"] == RAW and view["answer_fixed"] == GOOD and view["stt_uncertain"] == ["삼단계에"]
