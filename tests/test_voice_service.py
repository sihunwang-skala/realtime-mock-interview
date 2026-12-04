"""The voice Q&A over WebSocket: the screen's own event types in the screen's order. Fake speech and a scripted model."""
import array, asyncio, json, time
import httpx, pytest
from fastapi.testclient import TestClient
from qa_lab.core.llm import ScriptedLLM
from qa_lab.core.interjection import Decision
from qa_lab.service.app import create_app
from qa_lab.service.talks import TalkStore
from qa_lab.service.speech import TeamGpuSTT, clean
from tests.test_service import fake_caller, start

TOKEN = "unit-test-token-0123456789"; H = {"X-QA-Token": TOKEN}
# exactly the fields of frontend/src/types/qa.ts
FIELDS = {"QUESTION_STARTED": {"type", "text", "followup", "fu_type", "fu_depth", "fu_max", "interjection", "repeat", "evaluator", "warmup"}, "AGENT_THINKING": {"type"},
          "AGENT_SPEAKING": {"type", "state"}, "USER_SPEAKING": {"type", "partial"}, "ANSWER_COMPLETED": {"type", "text"}, "AGENT_INTERJECTED": {"type", "kind", "reason"}, "ERROR": {"type", "message"}}
LOUD = array.array("h", [3000, -3000] * 8000).tobytes()        # 1 s of "voice"
SILENT = bytes(32000)

class FakeSTT:
    def __init__(self): self.text = "대체 기사 명단을 만들어 결원에 대응하겠습니다."; self.calls = 0; self.fail = False
    async def transcribe(self, pcm, hint=""):
        self.calls += 1
        if self.fail: raise RuntimeError("stt down")
        return self.text
class FakeTTS:
    def __init__(self): self.said = []; self.fail = False
    async def stream(self, text, voice=None):
        self.said.append(text)
        if self.fail: raise RuntimeError("tts down")
        if getattr(self, "fail_first", 0) > 0: self.fail_first -= 1; raise RuntimeError("tts hiccup")
        yield bytes(2400); await asyncio.sleep(0.01); yield bytes(2400)

@pytest.fixture
def voice(monkeypatch):
    monkeypatch.setenv("QA_TOKEN", TOKEN); monkeypatch.delenv("QA_ALLOWED_ORIGINS", raising=False)
    monkeypatch.setattr("qa_lab.service.voice.PACE_BURST_S", 1e9)          # these tests send whole answers at once; the pacing limit has its own test
    stt, tts = FakeSTT(), FakeTTS()
    app = create_app(TalkStore(caller=fake_caller), speech=lambda: (stt, tts), engine_llm=lambda talk: ScriptedLLM(text="그 근거는 무엇인가요?"))
    with TestClient(app) as c:
        assert c.post("/api/talk/start", json=start(), headers=H).status_code == 200
        end = time.monotonic() + 5
        while not c.get("/api/live_questions", params={"talk_id": "a1"}, headers=H).json()["questions"]:
            assert time.monotonic() < end; time.sleep(0.02)
        yield c, stt, tts

import re as _re
OPENING = _re.compile(r"\s*이제 본 질문 시작하겠습니다\. \S+(?: \S+)* 평가위원이 먼저 질문하겠습니다\.")          # the announcement before the first real question

class Screen:
    def __init__(self, ws): self.ws = ws; self.events = []; self.audio = 0; self.raw = []             # raw: the question texts as the screen got them
    def send(self, cmd, **more): self.ws.send_text(json.dumps({"cmd": cmd, **more}))
    def until(self, pred):
        got = []
        while True:
            m = self.ws.receive()
            if m.get("bytes") is not None: self.audio += len(m["bytes"]); got.append({"type": "audio"}); continue
            assert m.get("text") is not None, m
            e = json.loads(m["text"]); got.append(e); self.events.append(e)
            assert set(e) == FIELDS[e["type"]], e
            if e["type"] == "QUESTION_STARTED": self.raw.append(e["text"]); e["text"] = OPENING.sub("", e["text"]).strip()          # the tests below compare the question itself
            if pred(e): return got
    def until_done(self): return self.until(lambda e: e["type"] == "AGENT_SPEAKING" and e["state"] == "done")
    def answer(self, pcm=LOUD, seconds=2):
        self.send("START_ANSWER")
        for _ in range(seconds): self.ws.send_bytes(pcm)
        self.send("FINISH_ANSWER")

def ticket(c): return c.post("/api/talk/a1/ticket", headers=H).json()["ticket"]
def kinds(got): return [e["type"] + (":" + e["state"] if e["type"] == "AGENT_SPEAKING" else "") for e in got if e["type"] != "audio" or True]

def test_a_ticket_needs_the_server_token_and_works_once(voice):
    c, _, _ = voice
    assert c.post("/api/talk/a1/ticket").status_code == 401 and c.post("/api/talk/nope/ticket", headers=H).json()["code"] == "unknown_talk"
    good = ticket(c)
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=good); s.send("START"); s.until_done()
    for bad in (good, "made-up", TOKEN):
        with c.websocket_connect("/ws/voice") as ws:
            s = Screen(ws); s.send("AUTH", ticket=bad); s.until(lambda e: e["type"] == "ERROR")
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("START"); s.until(lambda e: e["type"] == "ERROR")

def test_a_question_then_an_answer_then_the_next_question_in_the_screens_order(voice):
    c, stt, tts = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START")
        got = kinds(s.until_done())
        assert got[:3] == ["AGENT_THINKING", "QUESTION_STARTED", "AGENT_SPEAKING:started"] and got[-2:] == ["AGENT_SPEAKING:synth_done", "AGENT_SPEAKING:done"] and "audio" in got
        s.answer(); got = s.until_done(); names = [x for x in kinds(got) if x != "USER_SPEAKING"]
        assert names.index("AGENT_THINKING") < names.index("ANSWER_COMPLETED") < names.index("QUESTION_STARTED") < names.index("AGENT_SPEAKING:started") < names.index("AGENT_SPEAKING:done")
        q = next(e for e in got if e["type"] == "QUESTION_STARTED"); assert q["fu_max"] == 4 and q["fu_depth"] == (1 if q["followup"] else 0) and q["repeat"] is False
    turns = c.get("/api/talk/a1/answers", headers=H).json()["turns"]
    assert len(turns) == 1 and turns[0]["answer"] and turns[0]["next"] and turns[0]["first_audio_s"] >= 0

def test_silence_makes_no_speech_call_and_the_same_question_is_read_again(voice):
    c, stt, _ = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START")
        first = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        s.answer(SILENT); got = s.until_done(); again = next(e for e in got if e["type"] == "QUESTION_STARTED")
        assert again["repeat"] is True and again["text"] == "마이크 소리가 들어오지 않았어요. 다시 여쭙겠습니다. " + first["text"] and stt.calls == 0 and "ANSWER_COMPLETED" not in kinds(got)

def test_a_speech_to_text_failure_repeats_the_question_instead_of_ending(voice):
    c, stt, _ = voice; stt.fail = True
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        s.answer(); got = s.until_done()
        assert next(e for e in got if e["type"] == "QUESTION_STARTED")["repeat"] is True and "ERROR" not in kinds(got)
    assert c.get("/api/talk/a1/answers", headers=H).json()["turns"][0]["stt_failed"] is True

def test_asking_to_hear_it_again_repeats_the_same_question(voice):
    c, stt, _ = voice; stt.text = "다시 말씀해 주세요"
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START")
        first = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        s.answer(seconds=1); again = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        assert again["repeat"] is True and again["text"] == "네, 다시 말씀드릴게요. " + first["text"] and again["followup"] is False

def test_an_interruption_comes_before_its_question(voice, monkeypatch):
    c, stt, _ = voice
    async def decide(self, partial, elapsed): return Decision(True, "같은 말이 반복됨", "repetition", "t")
    from qa_lab.core.engine import QAEngine
    monkeypatch.setattr(QAEngine, "should_interject", decide)
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        s.send("START_ANSWER")
        for _ in range(5): ws.send_bytes(LOUD)
        got = s.until_done(); names = kinds(got)
        assert names.index("USER_SPEAKING") < names.index("AGENT_INTERJECTED") < names.index("QUESTION_STARTED")
        assert next(e for e in got if e["type"] == "QUESTION_STARTED")["interjection"] is True

def test_no_voice_for_the_question_is_an_error_the_screen_can_show(voice):
    c, _, tts = voice; tts.fail = True
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until(lambda e: e["type"] == "ERROR")

def test_one_voice_hiccup_does_not_end_the_practice(voice):
    c, _, tts = voice; tts.fail_first = 1
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); got = s.until_done()
        assert not any(e["type"] == "ERROR" for e in got) and any(e["type"] == "QUESTION_STARTED" for e in got)

def test_deleting_the_talk_stops_a_practice_that_is_running(voice):
    c, _, _ = voice
    store = c.app.state.talks if hasattr(c.app.state, "talks") else None
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        session = store.talks["a1"].voice; assert session is not None and session.state != "closed"
        assert c.delete("/api/talk/a1", headers=H).status_code == 200
        end = time.monotonic() + 3
        while session.state != "closed" and time.monotonic() < end: time.sleep(0.02)
        assert session.state == "closed"                       # the practice was stopped with its talk
        assert c.delete("/api/talk/a1", headers=H).json()["code"] == "unknown_talk"          # already gone: the backend treats this as done

def test_my_own_question_is_asked(voice):
    c, _, _ = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START", my_questions=["야간 배송 책임자는 누구인지 설명해 주시겠어요?"])
        q = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED"); assert "야간 배송" in q["text"]

def test_another_origin_is_refused_when_a_list_is_set(voice, monkeypatch):
    c, _, _ = voice; monkeypatch.setenv("QA_ALLOWED_ORIGINS", "https://team.example")
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect("/ws/voice", headers={"origin": "https://other.example"}) as ws: ws.receive_text()

def test_the_team_gpu_adapter_sends_float32_and_waits_when_busy():
    seen = []
    def handle(request):
        seen.append(request.content)
        return httpx.Response(503) if len(seen) == 1 else httpx.Response(200, json={"words": [{"word": "안녕하세요"}, {"word": " 반갑습니다"}], "dropped_segments": []})
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await TeamGpuSTT("http://stt.test", "large-v3-turbo", client).transcribe(LOUD[:3200])
    assert asyncio.run(run()) == "안녕하세요 반갑습니다" and len(seen) == 2 and b'name="model_name"' in seen[1] and len(seen[1]) > 6400
    assert clean("시청해주셔서 감사합니다.") == "" and clean("네, 감사합니다. 말씀드리겠습니다.") != ""

def test_the_outside_path_works_and_the_documents_words_are_the_speech_hint(voice):
    from qa_lab.service.voice import speech_hint
    hint = speech_hint("배송기사는 30명이다. 배송기사의 교육은 매월 한다. 배송기사를 배치한다.")
    assert "배송기사" in hint and hint.endswith("나올 수 있습니다.") and speech_hint("") == ""
    c, _, _ = voice
    with c.websocket_connect("/qa/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()

def test_a_compound_split_by_speech_to_text_is_joined_again_only_for_document_words():
    from qa_lab.service.voice import heal_spacing, doc_words
    vocab = doc_words("배송풀은 총 30명이다. 교육 시간은 6시간이다. 배송 기사를 둔다.")
    assert heal_spacing("기존 배송 풀 20명을 먼저 배치합니다.", vocab) == "기존 배송풀 20명을 먼저 배치합니다."
    assert heal_spacing("교육 시간은 충분합니다.", vocab) == "교육 시간은 충분합니다." and heal_spacing("다음 달 배치", vocab) == "다음 달 배치"

def turns_after_the_end(c, n=1):
    end = time.monotonic() + 5
    while len(got := c.get("/api/talk/a1/answers", headers=H).json()["turns"]) < n and time.monotonic() < end: time.sleep(0.02)
    return got

def test_an_answer_cut_off_by_the_end_is_kept_and_marked_unfinished(voice):
    c, stt, _ = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START")
        first = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        s.send("START_ANSWER")
        for _ in range(2): ws.send_bytes(LOUD)
        s.send("END_SESSION")
        turns = turns_after_the_end(c)
    assert len(turns) == 1 and turns[0]["question"] == first["text"] and stt.text in turns[0]["answer"]
    assert turns[0]["unfinished"] is True and turns[0]["next"] == "" and turns[0]["stt_failed"] is False
    assert len(c.get("/api/talk/a1/answers", headers=H).json()["turns"]) == 1          # never recorded twice

def test_a_screen_that_leaves_in_the_middle_of_an_answer_keeps_it_too(voice):
    c, stt, _ = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        s.send("START_ANSWER"); ws.send_bytes(LOUD); ws.send_bytes(LOUD)
        ws.close(); turns = turns_after_the_end(c)      # read before leaving the block: the test client cancels the server task there
    assert len(turns) == 1 and turns[0]["unfinished"] is True and turns[0]["answer"]

def test_ending_without_an_open_answer_adds_nothing(voice):
    c, _, _ = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        s.answer(); s.until_done(); s.send("END_SESSION")
    turns = c.get("/api/talk/a1/answers", headers=H).json()["turns"]
    assert len(turns) == 1 and "unfinished" not in turns[0]

def test_ending_while_the_next_question_is_being_decided_keeps_the_finished_answer(voice):
    c, stt, _ = voice
    slow = stt.transcribe
    async def later(pcm, hint=""):
        await asyncio.sleep(0.4); return await slow(pcm, hint)
    stt.transcribe = later
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        s.answer(); s.until(lambda e: e["type"] == "AGENT_THINKING"); s.send("END_SESSION")
        turns = turns_after_the_end(c)
    assert len(turns) == 1 and turns[0]["answer"] and turns[0]["unfinished"] is False

def test_interruptions_are_voiced_while_the_person_is_still_speaking_and_the_same_sentence_is_used(voice, monkeypatch):
    c, _, tts = voice
    from qa_lab.core.engine import QAEngine
    go = {"cut_in": False}
    async def decide(self, partial, elapsed): return Decision(go["cut_in"], "같은 말이 반복됨", "repetition", "t")
    monkeypatch.setattr(QAEngine, "should_interject", decide)
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        s.send("START_ANSWER"); ws.send_bytes(LOUD)
        end = time.monotonic() + 5
        while not any("같은 설명이 반복" in t for t in tts.said) and time.monotonic() < end: time.sleep(0.02)
        ahead = list(tts.said)
        assert any("같은 설명이 반복" in t for t in ahead) and any("시간이 길어졌어요" in t for t in ahead)
        go["cut_in"] = True
        for _ in range(5): ws.send_bytes(LOUD)
        q = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
    assert q["interjection"] is True and q["text"] in ahead and tts.said.count(q["text"]) == 1        # made ahead, not made again

def test_a_question_that_must_come_back_is_asked_once_even_if_also_typed_and_the_report_is_made(voice):
    c, _, _ = voice
    talk = c.app.state.talks.talks["a1"]; old = "지난번에 틀린 질문은 무엇이었나요?"
    talk.ledger.add(old, 0)
    asked = []
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START", my_questions=[old])
        for _ in range(4):
            asked += [e["text"] for e in s.until_done() if e["type"] == "QUESTION_STARTED" and not e["repeat"]]
            s.answer()
        s.send("END_SESSION")
    assert asked.count(old) == 1
    end = time.monotonic() + 5
    while (r := c.get("/api/talk/a1/report", headers=H)).json().get("status") != "ready":
        assert time.monotonic() < end, r.json(); time.sleep(0.02)
    got = r.json()
    assert got["practice"] == 1 and got["sets"] and got["sets"][0]["items"][0]["answer"] and {"coming_back", "review_state", "summary", "evaluators", "unanswered"} <= set(got)
    assert all(i["seconds"] for s_ in got["sets"] for i in s_["items"] if i["answer"])
    assert c.get("/api/talk/a1/report").status_code == 401 and c.post("/api/talk/a1/next_round", json={"add": [old]}).status_code == 401
    assert old in [x["question"] for x in c.post("/api/talk/a1/next_round", json={"add": [old]}, headers=H).json()["coming_back"]["next"]]
    with c.websocket_connect("/ws/voice") as ws:                       # the next practice asks it again, without being typed
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); again = []
        for _ in range(3):
            again += [e["text"] for e in s.until_done() if e["type"] == "QUESTION_STARTED" and not e["repeat"]]
            if old in again: break
            s.answer()
        assert old in again

def test_the_reason_for_not_hearing_fits_what_was_recorded():
    from qa_lab.service.voice import why_unheard, loudness
    assert "받아쓰기" in why_unheard(True, 5, 900) and "짧게" in why_unheard(False, 0.6, 900)
    assert "들어오지" in why_unheard(False, 8, 5) and "작게" in why_unheard(False, 8, 150) and "알아듣지" in why_unheard(False, 8, 900)
    assert loudness(SILENT) == 0 and loudness(LOUD) > 2000 and loudness(b"") == 0
    quiet_with_one_click = SILENT * 4 + LOUD[:640]
    assert loudness(quiet_with_one_click) < 40

def test_any_evaluator_may_interrupt_but_never_the_one_who_is_asking():
    from qa_lab.service.voice import VoiceSession
    s = VoiceSession.__new__(VoiceSession); s.evaluator = "tech"
    picks = [s._interrupter("off_topic", "") for _ in range(10)]
    assert "tech" not in picks and len(set(picks)) == 5                  # spread over the others, not one of them
    assert s._interrupter("contradiction_rfp", "예산 150명 규모 숫자가 다릅니다") == "price"

def test_a_mic_check_and_two_practice_questions_come_first_and_leave_no_trace_in_the_record(voice):
    from qa_lab.service.voice import MIC_TEST, WARMUP
    c, stt, tts = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START", warmup=True)
        asked = []
        for _ in range(3):
            got = s.until_done(); asked.append(next(e for e in got if e["type"] == "QUESTION_STARTED"))
            heard = [e for e in got if e["type"] == "ANSWER_COMPLETED"]
            s.answer()
        got = s.until_done(); real = next(e for e in got if e["type"] == "QUESTION_STARTED")
        assert [q["text"] for q in asked] == [MIC_TEST, *WARMUP] and all(q["warmup"] is True for q in asked)
        assert real["warmup"] is False and real["repeat"] is False and "연습" not in real["text"] and "잘 들렸어요" not in real["text"]
        s.answer(); s.until_done(); s.send("END_SESSION")
    turns = c.get("/api/talk/a1/answers", headers=H).json()["turns"]
    assert turns and all(t["question"] not in (MIC_TEST, *WARMUP) for t in turns)

def test_the_mic_check_alone_says_what_was_heard_and_then_goes_on(voice):
    from qa_lab.service.voice import MIC_TEST
    c, stt, tts = voice; stt.text = "안녕하세요"
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START", mic_test=True)
        first = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED"); assert first["text"] == MIC_TEST and first["warmup"] is True
        s.answer(); got = s.until_done()
        assert any(e["type"] == "ANSWER_COMPLETED" and e["text"] == "안녕하세요" for e in got)
        real = next(e for e in got if e["type"] == "QUESTION_STARTED"); assert real["warmup"] is False and "마이크가 잘 들려요" not in real["text"]

def test_a_practice_answer_that_is_not_heard_gets_the_reason_and_the_same_question(voice):
    from qa_lab.service.voice import MIC_TEST
    c, stt, tts = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START", mic_test=True); s.until_done()
        s.answer(SILENT); again = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        assert again["warmup"] is True and again["repeat"] is True and again["text"] == "마이크 소리가 들어오지 않았어요. 다시 여쭙겠습니다. " + MIC_TEST

def test_seven_seconds_of_silence_asks_the_question_again_and_what_was_said_before_is_kept(voice):
    from qa_lab.service.voice import SILENCE_REASK
    c, stt, tts = voice; stt.text = "예비 서버로 전환해서 복구합니다."
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); first = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        s.send("START_ANSWER"); ws.send_bytes(LOUD); ws.send_bytes(LOUD)
        for _ in range(8): ws.send_bytes(SILENT)                                           # 8 s of nothing after 2 s of speech
        got = s.until(lambda e: e["type"] == "QUESTION_STARTED")
        again = next(e for e in got if e["type"] == "QUESTION_STARTED")
        assert again["text"] == f"{SILENCE_REASK} {first['text']}" and again["repeat"] is True and again["interjection"] is False and again["followup"] is False
        s.until_done(); s.send("START_ANSWER"); ws.send_bytes(LOUD); ws.send_bytes(LOUD); s.send("FINISH_ANSWER")     # goes on, then presses the button
        s.until(lambda e: e["type"] == "ANSWER_COMPLETED"); s.until_done(); s.send("END_SESSION")
    turns = c.get("/api/talk/a1/answers", headers=H).json()["turns"]
    assert turns[0]["question"] == first["text"] and turns[0]["answer"].count("복구합니다") >= 2           # both parts are one answer to the same question

def test_a_second_silence_with_nothing_said_goes_on_to_the_next_question(voice):
    from qa_lab.service.voice import SILENCE_SKIP
    from qa_lab.contracts import Action, Question
    c, stt, tts = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); first = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        eng = c.app.state.talks.talks["a1"].voice.e; eng.queue.items.append(Question("일정은 어떻게 관리하시겠습니까?", Action.SWITCH, None, 0.9, "user", ""))     # a next question exists
        s.send("START_ANSWER")
        for _ in range(8): ws.send_bytes(SILENT)
        s.until_done(); s.send("START_ANSWER")                                              # the question was asked again; silence goes on
        for _ in range(8): ws.send_bytes(SILENT)
        nxt = next(e for e in s.until(lambda e: e["type"] == "QUESTION_STARTED") if e["type"] == "QUESTION_STARTED")
        assert nxt["text"].startswith(SILENCE_SKIP) and nxt["repeat"] is False and first["text"] not in nxt["text"]
        s.send("END_SESSION")
    turns = c.get("/api/talk/a1/answers", headers=H).json()["turns"]
    assert turns[0]["question"] == first["text"] and turns[0]["answer"] == ""

def test_a_long_answer_is_not_cut_in_on_for_its_length():
    from qa_lab.core.interjection import RulePolicy
    p = RulePolicy([]); p.max_secs = None
    assert p.triggers("우선 구조를 설명드리고 이어서 일정을 말씀드리겠습니다", "설명해 주세요", 200.0, []).interject is False          # 200 s: no cut-in for length
    q = RulePolicy([]); assert q.triggers("우선 구조를 설명드리고 이어서 일정을 말씀드리겠습니다", "설명해 주세요", 200.0, []).kind == "overlong"    # the old default is still there for other callers

def test_seven_seconds_of_silence_in_a_practice_question_says_why_and_asks_again(voice):
    from qa_lab.service.voice import MIC_TEST
    c, stt, tts = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START", mic_test=True); s.until_done()
        s.send("START_ANSWER")
        for _ in range(8): ws.send_bytes(SILENT)                                           # nothing said, no button pressed
        again = next(e for e in s.until(lambda e: e["type"] == "QUESTION_STARTED") if e["type"] == "QUESTION_STARTED")
        assert again["warmup"] is True and again["repeat"] is True and again["text"].endswith(MIC_TEST) and "다시 여쭙겠습니다" in again["text"]

def test_steady_room_noise_and_a_click_do_not_hide_seven_seconds_of_silence(voice):
    from qa_lab.service.voice import SILENCE_REASK
    noise = array.array("h", [380, -380] * 8000).tobytes()                    # a laptop microphone with auto gain: above the "voiced" level all the time
    click = array.array("h", [9000, -9000] * 160).tobytes() + array.array("h", [380, -380] * 7680).tobytes()      # one 10 ms click inside a second of room noise
    c, stt, tts = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); first = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
        s.send("START_ANSWER")
        ws.send_bytes(click)
        for _ in range(7): ws.send_bytes(noise)                                               # 8 s of noise and one click, nobody speaking
        again = next(e for e in s.until(lambda e: e["type"] == "QUESTION_STARTED") if e["type"] == "QUESTION_STARTED")
        assert again["repeat"] is True and again["text"].startswith(SILENCE_REASK)

def test_real_speech_still_holds_the_silence_timer_back(voice):
    c, stt, tts = voice; stt.text = "예비 서버로 전환합니다."
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done(); s.send("START_ANSWER")
        for _ in range(4): ws.send_bytes(LOUD); ws.send_bytes(bytes(16000))                  # 4 x (1 s of voice, 0.5 s quiet): never 7 s of quiet
        s.send("FINISH_ANSWER"); got = s.until_done()
        assert not any(e["type"] == "QUESTION_STARTED" and e.get("repeat") for e in got)


def test_sound_arriving_faster_than_speech_is_dropped(voice, monkeypatch):
    monkeypatch.setattr("qa_lab.service.voice.PACE_BURST_S", 3.0)
    c, stt, _ = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done(); s.send("START_ANSWER")
        for _ in range(100): ws.send_bytes(bytes(3200))                      # 100 x 0.1 s = 10 s of sound, sent in an instant
        time.sleep(0.3); session = c.app.state.talks.talks["a1"].voice
        assert len(session.buf) / 2 / 16000 <= 3.6                           # about the 3 s head start (+ what real time allowed meanwhile), not 10 s


def test_the_first_real_question_is_announced_and_each_evaluator_says_who_they_are_once(voice):
    c, _, tts = voice
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START", warmup=False); first = s.until_done()
        q1 = next(e for e in first if e["type"] == "QUESTION_STARTED")
        assert s.raw[0].startswith("이제 본 질문 시작하겠습니다. ") and "평가위원이 먼저 질문하겠습니다." in s.raw[0] and s.raw[0].endswith(q1["text"])        # spoken and shown
        said_first = [t for t in tts.said if "이제 본 질문 시작하겠습니다" in t]; assert len(said_first) == 1
        for _ in range(6): s.answer(); s.until_done()
    intros = [t for t in tts.said if t.endswith("평가위원입니다.")]
    assert len(intros) == len(set(intros)) and len(intros) <= 6                                      # prepared ahead, one per evaluator, never twice
    assert not any(t.startswith("이제 본 질문") and t.count("이제 본 질문") > 1 for t in tts.said)      # announced once

def test_an_evaluator_who_cuts_in_for_the_first_time_says_who_they_are_and_what_was_caught(voice, monkeypatch):
    c, stt, tts = voice
    async def decide(self, partial, elapsed): return Decision(True, "RFP(G1) '12명' vs 답변 '50명'", "contradiction_rfp", "t")
    from qa_lab.core.engine import QAEngine
    monkeypatch.setattr(QAEngine, "should_interject", decide)
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        s.send("START_ANSWER")
        for _ in range(5): ws.send_bytes(LOUD)
        got = s.until_done(); q = next(e for e in got if e["type"] == "QUESTION_STARTED")
    assert q["interjection"] is True and "'12명'" in q["text"] and "'50명'" in q["text"] and "하셨어요" in q["text"]          # WHAT was caught, on the screen and in the voice
    assert any("'12명'" in t and "'50명'" in t for t in tts.said)
    who = q["evaluator"]; from qa_lab.core.evaluators import BY_KEY
    intro_said = f"{BY_KEY[who].name}입니다." in tts.said
    first_asker = next(t for t in s.raw[:1])
    assert intro_said or BY_KEY[who].name in first_asker                                           # introduced (here), or already announced as the first asker

def test_an_answer_is_cut_in_on_at_most_twice_in_a_row(voice, monkeypatch):
    c, stt, tts = voice; calls = []
    async def decide(self, partial, elapsed): calls.append(partial); return Decision(True, "같은 말이 반복됨", "repetition", "t")
    from qa_lab.core.engine import QAEngine
    monkeypatch.setattr(QAEngine, "should_interject", decide)
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        for round_ in range(2):                                             # two answers in a row are cut in on
            s.send("START_ANSWER")
            for _ in range(5): ws.send_bytes(LOUD)
            got = s.until_done(); assert any(e["type"] == "AGENT_INTERJECTED" for e in got), round_
        assert len(calls) == 2
        s.send("START_ANSWER")                                              # the third is not
        for _ in range(5): ws.send_bytes(LOUD)
        s.until(lambda e: e["type"] == "USER_SPEAKING")
        assert len(calls) == 2                                              # the interruption rule was not even asked
        s.send("FINISH_ANSWER"); got = s.until_done()
        assert not any(e["type"] == "AGENT_INTERJECTED" for e in got)
        s.send("START_ANSWER")                                              # an answer given through to the button starts the count again
        for _ in range(5): ws.send_bytes(LOUD)
        s.until(lambda e: e["type"] == "USER_SPEAKING"); assert len(calls) == 3
