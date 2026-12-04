"""The practice report, and the questions that come back."""
import asyncio, random
from qa_lab.core import qa_report as R
from qa_lab.core.ledger import Ledger, clean_state
from qa_lab.service.talks import TalkStore, Talk

TURNS = [
    {"question": "Q1?", "answer": "답1", "next": "Q2?", "followup": False, "evaluator": "tech", "source": "live"},
    {"question": "Q2?", "answer": "", "next": "Q2?", "evaluator": "tech", "source": "live"},                     # silence: read again
    {"question": "Q2?", "answer": "답2", "next": "F3?", "followup": True, "evaluator": "tech", "source": "live"},
    {"question": "F3?", "answer": "답3", "next": "F4?", "followup": True, "evaluator": "tech", "source": "fu"},
    {"question": "F4?", "answer": "답4", "next": "Q5?", "followup": False, "evaluator": "tech", "source": "fu"},
    {"question": "Q5?", "answer": "답5 말하는 중", "interrupted": "off_topic", "next": "I6?", "evaluator": "price", "source": "live"},
    {"question": "I6?", "answer": "", "next": "", "unfinished": True, "evaluator": "price", "source": "interjection"}]

def judged(verdict, **kw):
    return {"verdict": verdict, "good": kw.get("good", ""), "improve": "", "better_answer": "", "needs_check": False, "evidence": []}

def test_questions_followups_and_interruptions_form_sets():
    items = R.items_of(TURNS)
    assert [i["question"] for i in items] == ["Q1?", "Q2?", "F3?", "F4?", "Q5?", "I6?"]
    for i, v in zip(items[:5], ["맞음", "맞음", "부분 맞음", "모름", "틀림"]): i["grade"] = judged(v)
    got = R.build(items)
    assert [[x["label"] for x in s["items"]] for s in got["sets"]] == [["질문"], ["질문", "꼬리질문", "꼬리질문"], ["질문", "끼어들기"]]
    assert [x["n"] for s in got["sets"] for x in s["items"]] == [1, 2, 3, 4, 5, 6]
    assert [s["status"] for s in got["sets"]] == ["충분", "보통", "약함"]
    assert got["summary"]["answers"] == 5 and got["summary"]["first"] == 3 and got["summary"]["followups"] == 2
    assert got["summary"]["could_not_answer"] == 1 and "conclusion_first" not in got["summary"] and "no_evidence" not in got["summary"]
    assert [(c["key"], c["verdict"], c["questions"], c["followups"]) for c in got["evaluators"]] == [("tech", "흔들림", 2, 2), ("price", "막힘", 1, 0)]
    assert [(u["ref"], u["reason"], u["evaluator"]) for u in got["unanswered"]] == [("2-2", "답 못함", "tech"), ("3-1", "답변 없음", "tech" if False else got["sets"][2]["evaluator"])]
    assert [x["ref"] for s in got["sets"] for x in s["items"]] == ["1", "2", "2-1", "2-2", "3", "3-1"]
    assert got["sets"][1]["items"][2]["tags"] == [] and got["sets"][1]["items"][2]["verdict"] == "모름"

def test_a_thread_has_its_own_talk_time_from_the_question_to_the_last_answer():
    turns = [{"question": "Q1?", "answer": "a", "next": "F?", "followup": True, "evaluator": "tech", "asked_at": 100.0, "ended_at": 112.0},
             {"question": "F?", "answer": "b", "next": "Q2?", "evaluator": "tech", "asked_at": 114.0, "ended_at": 131.5},
             {"question": "Q2?", "answer": "c", "next": "", "evaluator": "price", "asked_at": 133.0, "ended_at": 140.0}]
    got = R.build(R.items_of(turns))
    assert [s["talk_seconds"] for s in got["sets"]] == [31.5, 7.0]
    assert R.build(R.items_of([{"question": "Q?", "answer": "a", "next": ""}]))["sets"][0]["talk_seconds"] is None

def test_a_question_the_record_added_itself_can_be_taken_out_again():
    """The service records questions by their wording (no source sentence), so removing a wrong one from the report finds it."""
    led = Ledger(None); led.apply(1, [{"q": "틀린 질문인가요?", "ref": "", "ok": False}])
    assert [x["q"] for x in led.due(2)] == ["틀린 질문인가요?"]
    assert led.drop("틀린 질문인가요?") and not led.items

def test_a_figure_in_the_feedback_that_no_document_has_is_flagged():
    docs = {"제안서": "구축 기간은 8개월이다.", "발표": "", "RFP": "구축 기간은 6개월 이내여야 한다."}
    base = {"verdict": "틀림", "quotes": ["구축 기간은 8개월이다"], "better_answer": ""}
    ok = R.checked({**base, "improve": "제안서는 8개월인데 답변은 6개월이라 서로 어긋납니다."}, "기간?", "6개월입니다", docs)
    bad = R.checked({**base, "improve": "제안서에는 12개월이라고 되어 있습니다."}, "기간?", "6개월입니다", docs)
    assert ok["needs_check"] is False and bad["needs_check"] is True

def test_a_quote_about_something_else_is_not_shown_as_the_basis():
    docs = {"제안서": "개인정보는 AES-256으로 암호화해 저장한다. 기존 도서관 시스템과는 표준 인터페이스로 연계한다.", "발표": "", "RFP": ""}
    raw = {"verdict": "틀림", "quotes": ["개인정보는 AES-256으로 암호화해 저장한다", "기존 도서관 시스템과는 표준 인터페이스로 연계한다"]}
    got = R.checked(raw, "기존 도서관 시스템과 어떤 인터페이스로 연계하시겠습니까?", "개인정보는 암호화합니다", docs)
    assert [e["quote"] for e in got["evidence"]] == ["기존 도서관 시스템과는 표준 인터페이스로 연계한다"]

def test_example_answer_needs_the_companys_own_words():
    docs = {"제안서": "구축 기간은 8개월이며 단계별로 검수한다.", "발표": "", "RFP": "구축 기간은 6개월 이내여야 한다."}
    base = {"verdict": "틀림", "better_answer": "구축 기간은 8개월입니다."}
    assert R.checked({**base, "quotes": ["구축 기간은 6개월 이내여야 한다"]}, "기간?", "몰라요", docs)["better_answer"] == ""          # only the RFP: not their answer
    ok = R.checked({**base, "quotes": ["구축 기간은 8개월이며 단계별로 검수한다"]}, "기간?", "6개월", docs)
    assert ok["better_answer"] and not ok["needs_check"]
    assert R.checked({**base, "better_answer": "12개월입니다.", "quotes": ["구축 기간은 8개월이며"]}, "기간?", "x", docs)["needs_check"]

def test_the_owners_example_of_coming_back():
    """연습 1 맞음 → 5 틀림 → 6 틀림 → 7 맞음 → 10 맞음 (끝)"""
    class Gaps:
        v = [4, 3]
        def randint(self, a, b): assert (a, b) == (2, 4); return self.v.pop(0)
    led = Ledger(None); rng = Gaps(); due = []
    for p, ok in ((1, True), (5, False), (6, False), (7, True), (10, True)):
        info = next(iter(led.apply(p, [{"q": "질문?", "ref": "", "ok": ok}], rng).values())); due.append(info["next_due"])
    assert due == [5, 6, 7, 10, None] and led.retired()

def test_a_correct_answer_never_returns_in_the_very_next_practice():
    for seed in range(40):
        led = Ledger(None); led.apply(1, [{"q": "q?", "ref": "", "ok": True}], random.Random(seed))
        assert not led.due(2) and led.due(5)

def test_added_comes_next_practice_even_after_two_correct_answers():
    led = Ledger(None)
    for p in (1, 5): led.apply(p, [{"q": "q?", "ref": "", "ok": True}])
    assert not led.due(50)
    led.add("q?", 5); assert [x["q"] for x in led.due(6)] == ["q?"] and not led.is_retired("q?")
    led.apply(6, [{"q": "q?", "ref": "", "ok": True}]); assert not led.due(7) and led.items and not next(iter(led.items.values()))["added"]
    assert led.drop("q?") and not led.items

def test_the_record_that_comes_back_from_outside_is_cleaned():
    led = Ledger(None); led.apply(3, [{"q": "q?", "ref": "", "ok": False}])
    assert clean_state(led.d) == {**led.d, "items": {k: {**v, "added": False, "ev": ""} for k, v in led.d["items"].items()}}
    assert clean_state({"practice": "x", "items": {"a": 1, "b": {"q": ""}}}) == {"practice": 0, "items": {}}
    assert clean_state("junk") == {"practice": 0, "items": {}} and Ledger(None, {"items": []}).items == {}

class _LQ:
    rfp = ""; proposal = "구축 기간은 8개월이며 단계별로 검수한다."; talk = ""; errors: list = []
    def __init__(self, answers): self.answers = answers
    async def gen(self, system, user):
        q = user.split("[질문]\n")[1].split("\n")[0]
        return {"verdict": self.answers.get(q, "맞음")}

def test_a_practice_updates_the_record_and_the_report():
    async def run():
        t = Talk("a", _LQ({"틀린 질문?": "틀림"}), "h", "p")
        t.finish_practice([{"question": "틀린 질문?", "answer": "x", "next": "맞은 질문?", "followup": False},
                           {"question": "맞은 질문?", "answer": "y", "next": "꼬리?", "followup": True},
                           {"question": "꼬리?", "answer": "z", "next": ""}], ["시간 없어 못 물은 질문?"])
        await t.wait_grading(5)
        back = t.coming_back()
        assert [x["question"] for x in back["next"]] == ["시간 없어 못 물은 질문?", "틀린 질문?"] or [x["question"] for x in back["next"]] == ["틀린 질문?", "시간 없어 못 물은 질문?"]
        assert [x["question"] for x in back["later"]] == ["맞은 질문?"]                 # the follow-up is not tracked by itself
        assert t.reports[1]["status"] == "ready" and t.reports[1]["unanswered"][-1]["reason"] == "시간이 없어 묻지 못함"
        t.finish_practice([]); assert t.practices == 1                                # nobody spoke: not a practice
        store = TalkStore(); store.talks["a"] = t
        code, body = store.next_round("a", {"add": ["꼬리?"]})
        assert code == 200 and "꼬리?" in [x["question"] for x in body["coming_back"]["next"]]
        assert store.next_round("a", {"add": [1]})[0] == 422 and store.report("a", 9)[0] == 404
        assert store.report("a")[1]["practice"] == 1 and store.report("a")[1]["review_state"]["practice"] == 1
    asyncio.run(run())

def test_every_wrong_one_is_asked_before_any_new_question():
    from qa_lab.core.ledger import inject, MAX_REVIEW
    from qa_lab.core.question_queue import QuestionQueue
    from qa_lab.core.live_questions import LIVE_BASE, LIVE_STEP
    class Eng:
        queue = QuestionQueue(); ref_of = staticmethod(lambda q: "")
    led = Ledger(None)
    led.apply(1, [{"q": f"{w} 항목의 근거는 무엇인가요?", "ref": "", "ok": False} for w in "가나다라마바사아"])
    led.apply(1, [{"q": "한 번 맞은 질문인가요?", "ref": "", "ok": True}], random.Random(0))
    eng = Eng(); inject(eng, led, 2)
    prios = [q.priority for q in eng.queue.pending()]
    assert len(prios) == MAX_REVIEW and min(prios) > LIVE_BASE
    eng2 = Eng(); eng2.queue = QuestionQueue(); led2 = Ledger(None); led2.apply(1, [{"q": "한 번 맞은 질문인가요?", "ref": "", "ok": True}], random.Random(0))
    inject(eng2, led2, 9)
    assert LIVE_BASE - 6 * LIVE_STEP < eng2.queue.pending()[0].priority < LIVE_BASE                     # reached early, not after every new one

def test_a_long_feedback_line_is_cut_at_a_sentence_end_never_in_the_middle_of_a_word():
    from qa_lab.core.qa_report import whole, LINE_MAX
    short = "방식을 설명하지 않고 다른 사람이 안다고만 말하셨어요."
    assert whole(short) == short
    long = ("전달 방식을 설명하지 않았어요. " * 20) + "제안서에는 월 1회 교육으로 되어 있어요 그런데 답변은 제 생각에"
    out = whole(long)
    assert len(out) <= LINE_MAX and out.endswith("어요.") and "제 생각에" not in out

def test_the_grading_prompt_separates_plan_questions_from_fact_questions_and_does_not_punish_what_the_documents_leave_out():
    from qa_lab.core.qa_report import SYS
    assert "계획·설계·검증·위험 대응 질문" in SYS and "자료에 없다는 이유만으로 감점하지 않는다" in SYS
    assert "하지 않은 것을 했다고" in SYS and "자료와 모순되는" in SYS            # still punished: claims of work not done, contradictions
    assert "아래 자료만 근거로" not in SYS and '"제안서에 없다"는 것 자체는 지적하지 않는다' in SYS

def test_grading_prompt_has_severity_overreach_stt_and_readiness_rules_and_the_report_carries_proposal_gap():
    from qa_lab.core.qa_report import SYS, checked
    for text in ("부수적 실수는 \"부분 맞음\"", "질문에 없던 조건", "자료의 용어와 한두 글자만 다르면", "이미 있는지 확인한다", "proposal_gap"):
        assert text in SYS, text
    g = checked({"verdict": "맞음", "good": "좋아요.", "proposal_gap": "건당 시간의 사전 실측이 없어요."}, "산식은?", "답", {"제안서": "상담사 2명"})
    assert g["proposal_gap"] == "건당 시간의 사전 실측이 없어요."

def test_a_registered_reference_answer_is_the_yardstick_and_is_never_shown_without_one():
    seen = []
    async def ask(system, user): seen.append((system, user)); return {"verdict": "맞음"}
    async def run():
        item = {"question": "Q?", "answer": "답입니다", "evaluator": "tech"}
        await R.grade(ask, dict(item), "rfp", "제안", "발표", "rfp")
        await R.grade(ask, {**item, "reference": "정답은 이것입니다"}, "rfp", "제안", "발표", "rfp")
    asyncio.run(run())
    (s0, u0), (s1, u1) = seen
    assert "[정답지]" not in u0 and R.REF_SYS not in s0                          # no reference: the grader works from the documents as before
    assert "[정답지]\n정답은 이것입니다" in u1 and R.REF_SYS in s1
    assert "모르겠다" in R.REF_SYS and "확인할 수 없다" in R.REF_SYS           # an answer that only says 'I do not know' is not the same as naming the limit

def test_the_report_names_all_six_evaluators_even_when_only_some_asked():
    built = R.build(R.items_of([{"question": "Q?", "answer": "답", "next": "", "evaluator": "tech", "source": "live"}]))
    assert [r["key"] for r in built["roster"]] == ["business", "tech", "security", "price", "people", "external"]
    assert {r["key"]: r["asked"] for r in built["roster"]}["tech"] == 1 and sum(r["asked"] for r in built["roster"]) == 1
    assert all(r["name"] and r["looks_at"] and r["voice"] for r in built["roster"]) and [c["key"] for c in built["evaluators"]] == ["tech"]
