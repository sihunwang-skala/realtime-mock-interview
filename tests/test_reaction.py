"""The short reaction before the next question: chosen by code, made ahead, never waited for."""
import time
from qa_lab.contracts import Action
from qa_lab.core.reaction import Reactions, kind_for, POOLS, LONG_CHARS
from tests.test_voice_service import voice, ticket, Screen, H            # noqa: F401  (fixture)

SHORT, LONG = "네 그렇게 하겠습니다.", "담당자가 매주 기록을 확인하고 다음 점검에 반영하겠습니다. " * 6

def test_when_something_is_said_and_when_not():
    ask = lambda ans, act=Action.SWITCH, dk=False, j="", last=False: kind_for(ans, act, dk, j, last)
    assert len(LONG) >= LONG_CHARS and ask(LONG) == "long" and ask(SHORT) is None
    assert ask(LONG, j="충분") == "good" and ask(SHORT, j="충분") is None and ask(LONG, j="아님") is None          # no thanks for an answer that missed the question
    assert ask(SHORT, dk=True) == "unknown" and ask(LONG, last=True) is None                                 # not twice in a row
    for act in (Action.REPEAT, Action.CHALLENGE, Action.END): assert ask(LONG, act, j="충분") is None

def test_praise_is_only_in_the_judged_pool_and_the_same_phrase_is_not_used_twice_running():
    assert not any("잘 설명" in p or "이해했" in p for p in POOLS["long"] + POOLS["unknown"])
    r = Reactions(); seen = []
    for _ in range(8): p = r.peek("good"); assert r.peek("good") == p; r.used(p); seen.append(p)
    assert all(a != b for a, b in zip(seen, seen[1:]))

def test_the_reaction_is_made_while_the_person_speaks_and_is_not_part_of_the_question_text(voice):
    c, stt, tts = voice; stt.text = "잘 모르겠습니다."
    with c.websocket_connect("/ws/voice") as ws:
        s = Screen(ws); s.send("AUTH", ticket=ticket(c)); s.send("START"); s.until_done()
        s.send("START_ANSWER")
        end = time.monotonic() + 5
        while not any(t in POOLS["unknown"] for t in tts.said) and time.monotonic() < end: time.sleep(0.02)
        ws.send_bytes(bytes(32000)); ws.send_bytes(b"\x00\x10" * 16000); time.sleep(0.2); s.send("FINISH_ANSWER")
        q = next(e for e in s.until_done() if e["type"] == "QUESTION_STARTED")
    turn = c.get("/api/talk/a1/answers", headers=H).json()["turns"][0]
    assert turn["reaction"] in POOLS["unknown"] and turn["reaction"] not in q["text"] and tts.said.count(turn["reaction"]) == 1
