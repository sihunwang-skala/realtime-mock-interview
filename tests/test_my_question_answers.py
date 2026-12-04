"""The person's added questions: always get their turn, and the report carries what their own materials answer. Made-up documents."""
import asyncio, time
from fastapi.testclient import TestClient
from qa_lab.contracts import Action, Assessment, Question
from qa_lab.core import prepared_answers as PA
from qa_lab.core.engine import QAEngine
from qa_lab.core.llm import ScriptedLLM
from qa_lab.service.app import create_app
from qa_lab.service.talks import TalkStore
from tests.test_service import fake_caller, start
from tests.test_voice_service import FakeSTT, FakeTTS, Screen, TOKEN, H

DOCS = {"제안서": "화분 관리 담당자는 총 12명을 배치합니다. 점검은 매주 실시합니다.", "발표": "점검 결과는 다음 날 공유하겠습니다.", "RFP": "담당자는 10명 이상 배치해야 합니다."}
def got(quotes, answer="담당자는 총 12명을 배치합니다.", found=True): return PA.checked({"found": found, "answer": answer, "quotes": quotes}, "담당자는 몇 명인가요?", DOCS)

def test_an_answer_stands_only_on_the_companys_own_words_found_in_the_documents():
    ok = got(["화분 관리 담당자는 총 12명을 배치합니다."]); assert ok["found"] and ok["evidence"][0]["source"] == "제안서" and not ok["needs_check"]
    assert got(["점검 결과는 다음 날 공유하겠습니다."], "점검 결과는 다음 날 공유합니다.")["evidence"][0]["source"] == "발표"
    assert not got(["담당자는 스무 명을 새로 채용합니다."])["found"]                                      # an invented quote
    rfp_only = got(["담당자는 10명 이상 배치해야 합니다."]); assert not rfp_only["found"] and rfp_only["model_answer"] == "" and rfp_only["evidence"][0]["source"] == "RFP"
    assert got(["화분 관리 담당자는 총 12명을 배치합니다."], "담당자는 총 25명을 배치합니다.")["needs_check"]          # a figure the quotes do not hold
    assert not got(["화분 관리 담당자는 총 12명을 배치합니다."], found=False)["found"]
    differ = PA.checked({"found": True, "answer": "담당자는 총 12명을 배치합니다.", "quotes": ["화분 관리 담당자는 총 12명을 배치합니다."], "note": "발표와 제안서의 인원이 다릅니다."}, "q", DOCS)
    assert differ["needs_check"] and differ["note"]

def test_while_my_questions_wait_a_follow_up_goes_only_one_deep():
    e = QAEngine(ScriptedLLM(), [], strategy="two_track", interjection="rule"); v = {"verdict": "맞음"}
    e.followups = 1; assert e.next_action(v, Assessment()) == Action.DEEPEN
    e.queue.items.append(Question("내가 넣은 질문입니까?", Action.SWITCH, None, 0.99, "user", ""))
    assert e.next_action(v, Assessment()) == Action.SWITCH
    e.followups = 0; assert e.next_action(v, Assessment()) == Action.DEEPEN

PROPOSAL = "배송 기사는 총 30명을 확보하여 운영합니다."
def caller(spec):
    base = fake_caller(spec)
    async def ask(system, user):
        if system == PA.SYS:
            if "없는 내용" in user.split("[질문]\n")[1]: return {"found": False, "answer": "", "quotes": []}
            await asyncio.sleep(0.2); return {"found": True, "answer": "배송 기사는 총 30명을 확보합니다.", "quotes": [PROPOSAL]}
        return await base(system, user)
    return ask

def test_the_report_marks_my_questions_with_what_the_materials_answer(monkeypatch):
    monkeypatch.setenv("QA_TOKEN", TOKEN); monkeypatch.delenv("QA_ALLOWED_ORIGINS", raising=False)
    app = create_app(TalkStore(caller=caller), speech=lambda: (FakeSTT(), FakeTTS()), engine_llm=lambda t: ScriptedLLM(text="그 근거는 무엇인가요?"))
    mine = ["배송 기사는 몇 명인가요?", "자료에 없는 내용도 답이 있나요?"]
    with TestClient(app) as c:
        assert c.post("/api/talk/start", json=start(proposal=PROPOSAL), headers=H).status_code == 200
        with c.websocket_connect("/ws/voice") as ws:
            s = Screen(ws); s.send("AUTH", ticket=c.post("/api/talk/a1/ticket", headers=H).json()["ticket"]); t = time.monotonic(); s.send("START", my_questions=mine)
            first = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
            assert first["text"] == mine[0] and all("30명" not in str(e) for e in s.events)          # the prepared answer never reaches the practice screen
            end = time.monotonic() + 5
            while True:
                rep = c.get("/api/talk/a1/answers", headers=H).json()
                if all(q["status"] != "preparing" for q in rep["my_questions"]): break
                assert time.monotonic() < end; time.sleep(0.05)
        a, b = rep["my_questions"]
    assert a == {"question": mine[0], "asked": True, "status": "ready", "found": True, "model_answer": "배송 기사는 총 30명을 확보합니다.", "evidence": [{"source": "제안서", "quote": PROPOSAL}], "missing": "", "note": "", "needs_check": False}
    assert b["asked"] is False and b["status"] == "ready" and b["found"] is False and b["model_answer"] == ""
