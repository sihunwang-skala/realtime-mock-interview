"""What the screen asked of the server: all 20 of the person's questions are asked, ahead of the generated ones; follow-ups and interruptions keep the examiner."""
import asyncio
from qa_lab.core.engine import QAEngine
from qa_lab.core.llm import ScriptedLLM
from qa_lab.core.user_questions import add_converted, quick_convert, MAX_USER_Q
from qa_lab.core import live_questions as LQ
from qa_lab.service.voice import VoiceSession

TOPICS = ["창고 임대 계약", "야간 배송 책임자", "반품 처리 기한", "차량 정비 주기", "고객 상담 시간", "포장재 재활용", "우천 시 지연", "신입 교육 방식", "재고 실사 방법", "도난 사고 보상",
          "전기차 충전소", "명절 물량 급증", "해외 통관 절차", "냉장 식품 온도", "기사 휴게 공간", "주소 오류 수정", "파손 보험 범위", "지역 거점 확장", "정산 지급 날짜", "비상 연락 체계"]

def test_all_twenty_are_kept_asked_first_and_do_not_push_the_generated_ones_out():
    assert MAX_USER_Q == 20
    lq = LQ.LiveQuestions("", "배송 기사는 총 30명을 확보하여 운영합니다.", None, None, crit=[])
    for i in range(30): lq.pool.q[i + 1] = {"id": i + 1, "rank": 3, "kind": "수치근거", "criterion": "", "points": 0, "core": False, "proposal_quote": f"근거 {i}", "talk_quote": "", "question": f"생성 질문 {i}번 {'가나다라마바사아자차카타파하거너더러머버서어저처커터퍼허고노'[i]}항목의 산출 근거는 무엇입니까?", "status": "open", "ready_at": i}
    for live_first in (False, True):
        eng = QAEngine(ScriptedLLM(), [], interjection="off"); eng.live = lq
        if live_first: eng.sync_bank()
        mine = [f"{t}은 어떻게 정하셨는지 설명해 주시겠어요?" for t in TOPICS]
        got = add_converted(eng, [{"raw": m, "q": quick_convert(m), "ref": ""} for m in mine], keep_wording=True)
        assert [g["status"] for g in got] == ["added"] * 20
        first = eng.first_question(); asked = [first]
        while (q := eng._pop_fresh()) is not None: eng._asked(q); asked.append(q)
        assert [q.source for q in asked[:20]] == ["user"] * 20 and [q.text for q in asked[:20]] == mine
        assert sum(q.source == "live" for q in asked) == 30, live_first

def test_a_long_question_of_the_screens_500_characters_is_not_cut_at_300():
    long = "배송 " * 150 + "방식은 무엇입니까?"
    assert 400 < len(long) <= 500 and quick_convert(long) == long

def test_follow_ups_interruptions_and_repeats_keep_the_same_examiner():
    sent = []
    async def event(d): sent.append(d)
    class Talk: passage = "배송 기사 서른 명"
    async def run():
        s = VoiceSession(Talk(), QAEngine(ScriptedLLM(), [], interjection="off"), None, None, event, None)
        s._speak = lambda text, *_: asyncio.sleep(0)
        await s.ask("개인정보 보안은 어떻게 지킵니까?")
        await s.ask("그 예산은 얼마입니까?", followup=True)
        await s.ask("말씀 중에 잠시만요. 서버 구성은 어떻게 됩니까?", interjection=True)
        await s.ask("서버 구성은 어떻게 됩니까?", repeat=True)
        await s.ask("총 사업비는 얼마입니까?")
        await asyncio.sleep(0)
    asyncio.run(run())
    assert [d["evaluator"] for d in sent] == ["security"] * 4 + ["price"]

def test_the_same_text_twice_is_asked_once():
    eng = QAEngine(ScriptedLLM(), [], interjection="off")
    q = "야간 배송 책임자는 누구입니까?"
    assert [g["status"] for g in add_converted(eng, [{"raw": q, "q": q}, {"raw": q, "q": q + " "}], keep_wording=True)] == ["added", "duplicate"]
