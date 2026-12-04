"""The same question must not come back: other wording, silence, another practice. And the violation question names the condition.
Made-up documents."""
import asyncio, time
from qa_lab.core import duplicates as DUP
from qa_lab.core.engine import QAEngine, spoken_condition
from qa_lab.core.interjection import RequirementGuard, CONFIRM_SYS
from qa_lab.core.live_questions import LiveQuestions, sync_queue
from qa_lab.core.llm import ScriptedLLM
from tests.test_voice_service import voice, ticket, Screen, H, SILENT            # noqa: F401  (fixture)

PROPOSAL = "화분은 매주 점검합니다.\n우산은 달마다 말립니다.\n1기 교육은 서른 명입니다.\n2기 교육은 마흔 명입니다."
ITEMS = [("화분 점검은 얼마나 자주 하십니까?", 0), ("화분 상태 확인 주기를 설명해 주시겠어요?", 0), ("1기 인원은 어떻게 정하셨습니까?", 2), ("2기 인원은 어떻게 정하셨습니까?", 3), ("우산은 어떻게 말리십니까?", 1)]
def build(judge):
    async def none(s, u): return {}
    async def check(s, u):
        return judge(u) if s == DUP.POOL_SYS else ({"same": [i for i, l in enumerate(u.split("[대기 질문]\n")[1].split("\n"), 1) if "화분" in l]} if s == DUP.ASKED_SYS else {})
    lq = LiveQuestions("", PROPOSAL, none, check)
    for text, line in ITEMS: assert lq.pool.add({"questions": [{"kind": "실현가능성", "proposal_quote": PROPOSAL.split("\n")[line], "question": text}]}, 0.0, "발표 전") == 1, text
    return lq

def engine(lq):
    e = QAEngine(ScriptedLLM(), [], strategy="two_track", interjection="rule"); e.live = lq; e.keep_going = True
    e._bank = {"qs": [], "done": True, "exhausted": True, "llm": None}; e._bank_i = 0; return e
def asked_all(e):
    out = []
    while (q := e._pop_fresh()) is not None: e._asked(q); out.append(q.text)
    return out

def test_of_two_questions_with_one_answer_only_one_is_asked_and_different_figures_stay_apart():
    lq = build(lambda u: {"same": [[1, 2], [3, 4]]}); asyncio.run(lq.dedupe())
    texts = [q["question"] for q in lq.askable()]
    assert sum("화분" in t for t in texts) == 1 and sum("기 인원" in t for t in texts) == 2          # 1기 and 2기 are not one question, whatever was said
    got = asked_all(engine(lq)); assert sum("화분" in t for t in got) == 1 and len(got) == 4

def test_a_twin_found_after_one_was_asked_does_not_come_next_and_a_follow_up_sets_twins_aside():
    lq = build(lambda u: {"same": []}); e = engine(lq); first = e.first_question()
    twin = ITEMS[1][0] if first.text == ITEMS[0][0] else ITEMS[0][0]
    by_text = {q["question"]: q for q in lq.pool.q.values()}; lq.mark_same(by_text[ITEMS[0][0]], by_text[ITEMS[1][0]])
    rest = asked_all(e); assert (first.text in (ITEMS[0][0], ITEMS[1][0])) is (twin not in rest)
    e2 = engine(lq); e2.same_skip = asyncio.run(lq.same_as_asked("화분은 누가 돌봅니까?")); assert not any("화분" in t for t in asked_all(e2))

def test_another_practice_starts_with_new_questions_and_repeats_only_when_all_were_asked():
    lq = build(lambda u: {"same": []})
    one = engine(lq); sync_queue(one, lq); first_two = [one._pop_fresh().text, one._pop_fresh().text]
    two = engine(lq); two.asked_before = set(first_two); got = asked_all(two); assert not set(first_two) & set(got) and len(got) == 3
    three = engine(lq); three.asked_before = {t for t, _ in ITEMS}; assert len(asked_all(three)) == 5

def test_nothing_heard_does_not_repeat_one_question_for_ever(voice):
    c, _, _ = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START")
        first = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")["text"]
        s.answer(SILENT); again = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        assert again["repeat"] is True and again["text"].endswith(first) and "다시 여쭙겠습니다." in again["text"]
        s.answer(SILENT); second = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        s.answer(SILENT); last = s.until(lambda e: e["type"] == "ERROR")[-1]
        assert "마이크" in last["message"] and (second["text"] != first or second["repeat"] is True)

def test_a_violation_question_names_the_condition_or_is_not_asked():
    assert spoken_condition("SER-001 | 개인정보 보호 | 모든 처리는 내부 서버에서 수행해야 한다.") == "모든 처리는 내부 서버에서 수행해야 한다"
    for bad in ("", "PER-001 | 시범", "모든 처리는 내부 서버에서", "가" * 120 + " 해야 한다", "자료에 없는 조건을 지켜야 한다"):
        assert spoken_condition(bad, ["모든 처리는 내부 서버에서 수행해야 한다."]) == "", bad
    e = QAEngine(ScriptedLLM(), [], strategy="two_track", interjection="rule")
    e.add_violation_question({"quote": "두 달에는 전체로 확대합니다", "requirement": ""}); assert e.__dict__.get("urgent_q") is None
    for need, want in (("외부로 개인정보를 보내지 말 것", "'외부로 개인정보를 보내지 말 것'이라는"), ("모든 처리는 내부에서 해야 한다", "'모든 처리는 내부에서 해야 한다'라는")):
        e2 = QAEngine(ScriptedLLM(), [], strategy="two_track", interjection="rule"); e2.policy.guard = None; e2.add_violation_question({"quote": "q", "requirement": need}); assert want in e2.urgent_q.text

def test_after_the_answer_a_violation_needs_a_second_look():
    for second, delivered in (({"confirmed": False}, 0), ({"confirmed": True}, 1)):
        class LLM:
            async def json(self, system, user, n=0):
                return second if system == CONFIRM_SYS else {"violation": True, "requirement": "r", "quote": "전체로 바로 확대합니다"}
        got = []; g = RequirementGuard(LLM(), []); g.on_late = got.append; g.key = "new question"
        asyncio.run(g._check("두 달 동안 전체로 바로 확대합니다.", ["r"], "old question")); assert len(got) == delivered
