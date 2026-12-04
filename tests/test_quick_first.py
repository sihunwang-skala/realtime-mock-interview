"""First questions at once when the whole talk arrives together, and the `ready` signal. Made-up sentences."""
import asyncio, time
import pytest
from fastapi.testclient import TestClient
from qa_lab.core import live_questions as LQ
from qa_lab.core.live_questions import Pool, quick_passages, sync_queue
from qa_lab.core.llm import ScriptedLLM
from qa_lab.core.engine import QAEngine
from qa_lab.service.app import create_app
from qa_lab.service.talks import TalkStore
from tests.test_service import start

TOKEN = "unit-test-token-0123456789"; H = {"X-QA-Token": TOKEN}
THINGS = ["화분", "우산", "의자", "달력", "가방", "시계", "연필", "거울", "수건", "안경", "열쇠", "신발",
          "책상", "창문", "지갑", "베개", "냄비", "바구니", "사다리", "돗자리", "물통", "장갑", "빗자루", "저울"]
BODY = [f"{x} 관리는 담당자가 매주 상태를 확인하고 기록을 남겨 다음 점검에 반영합니다." for x in THINGS]
TALK = "안녕하십니까, 발표를 맡은 담당자입니다. 목차는 세 가지입니다. " + " ".join(BODY)

def test_passages_come_from_different_places_in_whole_sentences_without_greetings():
    got = quick_passages(TALK)
    assert len(got) == 3 and all(150 <= len(p) <= 400 for p in got) and not any("안녕" in p or "목차" in p for p in got)
    assert all(p.endswith("반영합니다.") for p in got) and TALK.index(got[0]) < TALK.index(got[1]) < TALK.index(got[2])
    assert len({s for p in got for s in p.split(". ")}) == sum(len(p.split(". ")) for p in got)          # no sentence used twice

def test_a_short_talk_gets_fewer_pieces_and_an_empty_one_none():
    assert len(quick_passages(" ".join(BODY[:5]))) == 1 and quick_passages("안녕하세요. 감사합니다.") == [] and quick_passages("") == []

def test_a_talk_without_punctuation_is_still_cut():
    got = quick_passages(" ".join(s.rstrip(".") for s in BODY))
    assert len(got) == 3 and all(len(p) <= 400 for p in got)

def test_a_wrong_point_is_not_lost_to_a_quick_question_about_the_same_sentence():
    said = "담당자는 총 열두 명을 배치하여 운영하겠습니다."
    pool = Pool([], "", "담당자는 총 스무 명을 배치한다.", said)
    ask = "담당자 배치 인원은 어떻게 정하셨습니까?"
    assert pool.add({"questions": [{"kind": "남은영역", "talk_quote": said, "question": ask}]}, 0.0, "빠른 질문") == 1
    pool.q[1]["quick"] = True
    class Live:
        def askable(self, seed=0): return [q for q in pool.q.values() if q["rank"] != 1 or q.get("verified")]
    eng = QAEngine(ScriptedLLM(), [], strategy="two_track", interjection="rule"); lq = Live()
    sync_queue(eng, lq); first = eng.first_question(); assert first.text == ask
    wrong = "담당자 배치 인원은 어떻게 정하셨습니까, 제안서의 스무 명과 다른데 어느 쪽입니까?"
    assert pool.add({"questions": [{"kind": "불일치", "talk_quote": said, "question": wrong}]}, 1.0, "문장별 검수") == 1          # not a "duplicate"
    pool.q[2]["verified"] = True; sync_queue(eng, lq)
    assert [q.text for q in eng.queue.pending() if q.source == "live"] == [wrong]                                        # and it can still be asked

def caller(spec):
    """Quick questions answer at once; every other step takes long, as the real checks do."""
    async def ask(system, user):
        if system == LQ.QUICK_SYS:
            line = user.split("\n", 1)[1].split(". ")[0] + "."
            thing = line.split()[0]
            return {"question": f"{thing} {thing}함 {thing}표 {thing}장은 누가 살핍니까?", "quote": line}
        await asyncio.sleep(30); return {}
    return ask

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("QA_TOKEN", TOKEN)
    with TestClient(create_app(TalkStore(caller=caller))) as c:
        assert c.post("/api/talk/start", json=start(proposal=" ".join(BODY)), headers=H).status_code == 200
        yield c

def state(c): return c.get("/api/live_questions", params={"talk_id": "a1"}, headers=H).json()

def test_a_talk_sent_at_once_is_ready_while_the_checks_still_run(client):
    assert state(client)["ready"] is False
    assert client.post("/api/talk/end", json={"talk_id": "a1", "text": TALK}, headers=H).status_code == 200
    end = time.monotonic() + 3
    while not (s := state(client))["ready"]: assert time.monotonic() < end; time.sleep(0.02)
    assert s["done"] is False and len(s["questions"]) == 3 and all(q["talk_quote"] for q in s["questions"])
    client.post("/api/talk/end", json={"talk_id": "a1", "text": TALK}, headers=H)          # sent again: no second set
    time.sleep(0.1); assert len(state(client)["questions"]) == 3

def test_a_recording_sent_in_pieces_makes_no_quick_questions(client):
    assert client.post("/api/talk/chunk", json={"talk_id": "a1", "text": BODY[0], "start": 0.0, "end": 20.0}, headers=H).status_code == 200
    client.post("/api/talk/end", json={"talk_id": "a1", "text": TALK}, headers=H); time.sleep(0.3)
    assert state(client)["questions"] == [] and state(client)["ready"] is False
