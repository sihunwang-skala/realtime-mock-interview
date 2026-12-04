"""Weak spots of the delivery become questions about that point; code decides what may be asked. No model calls (a scripted one)."""
import time
import pytest
from fastapi.testclient import TestClient
from qa_lab.core import delivery as D, live_questions as LQ
from qa_lab.core.live_questions import order
from qa_lab.service.app import create_app
from qa_lab.service.talks import TalkStore

TOKEN = "unit-test-token-0123456789"; H = {"X-QA-Token": TOKEN}
QUOTE = "기본 단계에 35퍼센트를 배정하고 특화 단계에 30퍼센트를 배정합니다."
TALK = f"안녕하십니까. 지금부터 제안을 드리겠습니다. {QUOTE} 이상입니다."

def scripted(spec):
    async def ask(system, user):
        if system.startswith(D.SYS[:30]):
            return {"items": [{"n": 1, "use": True, "question": "단계별 비중을 말씀하실 때 말씀이 느려지셨는데, 기본 단계에 35퍼센트를 배정한 기준은 무엇인가요?", "talk_quote": QUOTE},
                              {"n": 2, "use": True, "question": "아무 상관 없는 질문입니까?", "talk_quote": QUOTE}]}
        return {}
    return ask

def finding(code="SLOW_SPEECH", **more): return {"code": code, "type": "improve", "start": 12.0, "end": 22.0, "slide": 3, "value": 180, "quote": QUOTE, **more}

def test_only_speech_findings_with_a_spoken_sentence_are_used():
    items, ignored = D.parse_delivery([finding(), finding("FILLER", start=40.0), finding("GAZE_AWAY"), finding("SLOW_SPEECH", type="hold"), {"code": "SLOW_SPEECH", "type": "improve", "start": 1}, "x"])
    assert [i["code"] for i in items] == ["SLOW_SPEECH", "FILLER"] and ignored == 3                  # a look, a hold and a spot with nothing said to ask about
    assert D.parse_delivery({"findings": [finding()]})[0] and D.parse_delivery('{"report": {"findings": []}}') == ([], 0)

def test_a_question_is_asked_only_when_it_is_about_that_moment_and_invents_no_figure():
    it = D.parse_delivery([finding()])[0][0]; known = {"35", "30"}
    assert D.usable("그 기본 단계 35퍼센트는 어떤 기준입니까?", it, known) == ""
    assert D.usable("전혀 다른 보안 인증 체계는 어떻게 하십니까?", it, known) == "그 순간의 내용을 묻지 않음"
    assert D.usable("기본 단계에 99퍼센트를 배정한 기준은 무엇입니까?", it, known) == "자료에 없는 숫자"
    assert D.usable("기본 단계 배정 기준을 말씀해 주세요", it, known) == "형식"

def test_the_weak_spots_that_belong_to_a_question_are_found_by_shared_words():
    items = D.parse_delivery([finding(), finding("FILLER", start=40.0, quote="강사 확보는 지역 거점 대학과 협력하여 모집합니다.")])[0]
    assert [n["code"] for n in D.notes_for(items, "단계별 비중은 어떻게 정했나요? 기본 단계 배정")] == ["SLOW_SPEECH"] and D.notes_for(items, "전혀 무관한 보안 질문") == []

def test_a_delivery_question_has_its_own_slot_in_the_order_and_never_fills_the_quota():
    rows = [{"id": i, "rank": 2, "kind": k, "points": 0, "ready_at": i, "proposal_quote": f"p{i}", "talk_quote": "", "core": False} for i, k in enumerate(["핵심주장", "핵심주장", "발표보완", "발표보완", "수치근거", "수치근거", "실현가능성", "차별성"])]
    assert [LQ.tier(q) for q in order(rows, [], 1)][:5] == ["claim", "delivery", "claim", "number", "delivery"] and "발표보완" not in [k for k in LQ.KINDS if LQ.KINDS[k] > 1 and k not in ("새약속", "발표보완")]

def test_the_endpoint_turns_findings_into_questions_that_pass_the_gates(monkeypatch):
    monkeypatch.setenv("QA_TOKEN", TOKEN); monkeypatch.setenv("QA_EXTERNAL", "0")
    with TestClient(create_app(TalkStore(caller=scripted))) as c:
        assert c.post("/api/talk/start", json={"talk_id": "d1", "rfp_text": "", "proposal_text": "기본 단계 35퍼센트, 특화 단계 30퍼센트로 편성한다."}, headers=H).status_code == 200
        assert c.post("/api/talk/end", json={"talk_id": "d1", "text": TALK}, headers=H).status_code == 200
        end = time.monotonic() + 8
        while not c.get("/api/live_questions", params={"talk_id": "d1"}, headers=H).json()["done"]: assert time.monotonic() < end; time.sleep(0.05)
        r = c.post("/api/talk/delivery", json={"talk_id": "d1", "findings": [finding(), finding("GAZE_AWAY")]}, headers=H).json()
        assert r["received"] == 1 and r["ignored"] == 1
        end = time.monotonic() + 8
        while True:
            qs = [q for q in c.get("/api/live_questions", params={"talk_id": "d1"}, headers=H).json()["questions"] if q["kind"] == "발표보완"]
            if qs or time.monotonic() > end: break
            time.sleep(0.05)
        assert len(qs) == 1 and "35퍼센트" in qs[0]["question"] and qs[0]["delivery"]["code"] == "SLOW_SPEECH" and qs[0]["delivery"]["slide"] == 3
        assert c.post("/api/talk/delivery", json={"talk_id": "d1", "findings": "x"}, headers=H).json()["code"] == "bad_findings"

def test_the_spoken_sentence_is_found_in_the_timed_pieces_of_a_live_recording():
    pieces = {0.0: (20.0, "안녕하십니까. 지금부터 제안을 드리겠습니다. 인원은 총 서른 명입니다. 이상입니다."), 25.0: (50.0, "기본 단계에 35퍼센트를 배정합니다. 특화 단계에 30퍼센트를 배정합니다.")}
    assert D.quote_at(pieces, 27.0) == "기본 단계에 35퍼센트를 배정합니다." and D.quote_at(pieces, 49.0) == "특화 단계에 30퍼센트를 배정합니다."
    assert D.quote_at(pieces, 22.0) == "" and D.quote_at({}, 5) == "" and D.quote_at(pieces, "x") == ""             # a gap between pieces, an upload without timed pieces
    filled = D.fill_quotes([{"code": "SLOW_SPEECH", "type": "improve", "start": 27.0}, {"code": "FILLER", "type": "improve", "start": 22.0}, {"code": "SLOW_SPEECH", "start": 5.0, "quote": "이미 있는 문장이 우선입니다 정말로"}], pieces)
    assert filled[0]["quote"].startswith("기본 단계") and "quote" not in filled[1] and filled[2]["quote"] == "이미 있는 문장이 우선입니다 정말로"

def test_an_endpoint_call_without_quotes_works_for_a_recording_sent_in_timed_pieces(monkeypatch):
    monkeypatch.setenv("QA_TOKEN", TOKEN); monkeypatch.setenv("QA_EXTERNAL", "0")
    with TestClient(create_app(TalkStore(caller=scripted))) as c:
        assert c.post("/api/talk/start", json={"talk_id": "d2", "rfp_text": "", "proposal_text": "기본 단계 35퍼센트, 특화 단계 30퍼센트로 편성한다."}, headers=H).status_code == 200
        assert c.post("/api/talk/chunk", json={"talk_id": "d2", "start": 0.0, "end": 30.0, "text": f"안녕하십니다. {QUOTE}"}, headers=H).status_code == 200
        assert c.post("/api/talk/end", json={"talk_id": "d2", "text": f"안녕하십니다. {QUOTE}"}, headers=H).status_code == 200
        end = time.monotonic() + 8
        while not c.get("/api/live_questions", params={"talk_id": "d2"}, headers=H).json()["done"]: assert time.monotonic() < end; time.sleep(0.05)
        f = {"code": "SLOW_SPEECH", "type": "improve", "start": 20.0, "end": 28.0, "slide": 2}                 # no quote
        assert c.post("/api/talk/delivery", json={"talk_id": "d2", "findings": [f]}, headers=H).json()["received"] == 1

def test_a_quote_the_engine_heard_slightly_differently_is_matched_to_the_talk_sentence():
    talk = "안녕하십니까. 기본 단계에 35퍼센트를 배정하고 특화 단계에 30퍼센트를 배정합니다. 프로젝트 단계는 십오 퍼센트입니다."
    assert D.ground_quote("기본 단계에 35퍼센트를 배정하고 특화 단계에 30퍼센트를 배정합…", talk).startswith("기본 단계에 35퍼센트를")          # cut by the engine, still in the talk
    assert D.ground_quote("기본 단계에 35%를 배정하고 특화 단계에 30%를 배정합니다.", talk) == "기본 단계에 35퍼센트를 배정하고 특화 단계에 30퍼센트를 배정합니다."
    assert D.ground_quote("전혀 다른 보안 인증 체계를 설명하고 있습니다 정말로", talk) == "" and D.ground_quote("", talk) == "" and D.ground_quote("기본 단계 배정", "") == ""

def test_each_delivery_question_carries_the_weak_spot_it_was_written_from_even_when_two_share_a_sentence(monkeypatch):
    def two(spec):
        async def ask(system, user):
            if system.startswith(D.SYS[:30]):
                return {"items": [{"n": 1, "use": True, "question": "단계별 비중을 말씀하실 때 속도가 빨라지셨는데, 기본 단계에 35퍼센트를 배정한 기준은 무엇인가요?", "talk_quote": QUOTE},
                                  {"n": 2, "use": True, "question": "기본 단계 배정을 말씀하실 때 잠시 멈추셨는데, 특화 단계 30퍼센트는 어떤 근거로 정하셨나요?", "talk_quote": QUOTE}]}
            return {}
        return ask
    monkeypatch.setenv("QA_TOKEN", TOKEN); monkeypatch.setenv("QA_EXTERNAL", "0")
    with TestClient(create_app(TalkStore(caller=two))) as c:
        assert c.post("/api/talk/start", json={"talk_id": "d3", "rfp_text": "", "proposal_text": "기본 단계 35퍼센트, 특화 단계 30퍼센트로 편성한다."}, headers=H).status_code == 200
        assert c.post("/api/talk/end", json={"talk_id": "d3", "text": TALK}, headers=H).status_code == 200
        end = time.monotonic() + 8
        while not c.get("/api/live_questions", params={"talk_id": "d3"}, headers=H).json()["done"]: assert time.monotonic() < end; time.sleep(0.05)
        both = [finding("FAST_SPEECH", start=10.0), finding("MID_PAUSE", start=20.0, end=21.5)]                  # the same sentence for two neighbouring windows
        assert c.post("/api/talk/delivery", json={"talk_id": "d3", "findings": both}, headers=H).json()["received"] == 2
        end = time.monotonic() + 8
        while True:
            qs = [q for q in c.get("/api/live_questions", params={"talk_id": "d3"}, headers=H).json()["questions"] if q["kind"] == "발표보완"]
            if len(qs) == 2 or time.monotonic() > end: break
            time.sleep(0.05)
        got = {q["delivery"]["code"]: q["question"] for q in qs}
        assert "속도가 빨라지셨" in got["FAST_SPEECH"] and "잠시 멈추셨" in got["MID_PAUSE"]
