"""The team-server API: token, one store per talk_id, resends, and nothing from the demo server. No model calls."""
import asyncio, json, subprocess, sys, time
import pytest
from fastapi.testclient import TestClient
from qa_lab.core import live_questions as LQ
from qa_lab.service.app import create_app
from qa_lab.service.talks import TalkStore

TOKEN = "unit-test-token-0123456789"; H = {"X-QA-Token": TOKEN}
CALLS: list = []
def fake_caller(spec):
    async def ask(system, user):
        CALLS.append(system)
        if system.startswith(LQ.SYS):                       # one question about this talk's own proposal sentence
            line = user.split("[제안서]\n")[1].split("\n")[0]
            return {"questions": [{"kind": "수치근거", "criterion": "", "proposal_quote": line, "question": f"'{line[:18]}'의 근거는 무엇입니까?"}]}
        return {}
    return ask

def start(tid="a1", proposal="배송 기사는 총 30명을 확보하여 운영합니다.", **more): return {"talk_id": tid, "rfp_text": "", "proposal_text": proposal, **more}

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("QA_TOKEN", TOKEN); CALLS.clear()
    with TestClient(create_app(TalkStore(caller=fake_caller))) as c: yield c

def post(c, path, body): return c.post(path, json=body, headers=H)
def wait(c, tid, pred, limit=5.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        s = c.get("/api/live_questions", params={"talk_id": tid}, headers=H).json()
        if pred(s): return s
        time.sleep(0.02)
    raise AssertionError(s)

def test_every_talk_endpoint_needs_the_token_and_health_does_not(client):
    for headers in ({}, {"X-QA-Token": "wrong-token-000000000000"}):
        for path in ("/api/talk/start", "/api/talk/chunk", "/api/talk/end", "/api/qa_materials"):
            assert client.post(path, json=start(), headers=headers).status_code == 401
        assert client.get("/api/live_questions", params={"talk_id": "a1"}, headers=headers).status_code == 401
        assert client.delete("/api/talk/a1", headers=headers).status_code == 401
    assert client.get("/health").json()["ok"] is True and CALLS == []

def test_the_service_does_not_start_without_a_token(monkeypatch):
    monkeypatch.delenv("QA_TOKEN", raising=False); monkeypatch.delenv("QA_ALLOW_NO_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        with TestClient(create_app(TalkStore(caller=fake_caller))): pass
    monkeypatch.setenv("QA_TOKEN", "short")
    with pytest.raises(RuntimeError):
        with TestClient(create_app(TalkStore(caller=fake_caller))): pass

def test_demo_endpoints_are_not_in_the_service(client):
    for path in ("/api/passage", "/api/key", "/api/real_delete", "/api/upload", "/v2", "/docs", "/openapi.json"):
        assert client.post(path, json={}, headers=H).status_code in (404, 405), path

def test_two_talks_never_mix(client):
    post(client, "/api/talk/start", start("a1", "배송 기사는 총 30명을 확보하여 운영합니다."))
    post(client, "/api/talk/start", start("b2", "도서관 좌석은 모두 200석으로 계획합니다."))
    a = wait(client, "a1", lambda s: s["questions"]); b = wait(client, "b2", lambda s: s["questions"])
    assert all("배송" in q["question"] for q in a["questions"]) and all("도서관" in q["question"] for q in b["questions"])
    assert post(client, "/api/talk/chunk", {"talk_id": "a1", "seq": 0, "text": "배송 이야기를 시작합니다."}).json()["next_seq"] == 1
    assert client.get("/api/live_questions", params={"talk_id": "b2"}, headers=H).json()["next_seq"] == 0

def test_start_again_is_harmless_but_other_documents_under_the_same_id_are_refused(client):
    assert post(client, "/api/talk/start", start()).json()["duplicate"] is False
    wait(client, "a1", lambda s: s["stage"] == "발표 대기"); n = len(CALLS)
    again = post(client, "/api/talk/start", start()); assert again.json()["duplicate"] is True and len(CALLS) == n
    other = post(client, "/api/talk/start", start(proposal="다른 제안서 문장입니다. 내용이 다릅니다.")); assert other.status_code == 409 and other.json()["code"] == "talk_exists"

@pytest.mark.parametrize("body,code", [({"talk_id": "../x", "proposal_text": "가"}, "bad_talk_id"), ({"talk_id": "a", "proposal_text": 3}, "bad_text"),
                                       ({"talk_id": "a", "proposal_text": "가", "llm": "ollama:phi4-mini:3.8b"}, "bad_model")])
def test_bad_start_requests_are_explained(client, body, code):
    r = post(client, "/api/talk/start", body); assert r.status_code == 422 and r.json()["code"] == code

def test_a_talk_can_start_without_a_proposal_and_the_talk_stands_in_for_it(client):
    r = post(client, "/api/talk/start", start("np", proposal="")); assert r.status_code == 200 and r.json()["proposal_missing"] is True
    wait(client, "np", lambda s: s["stage"] == "발표 대기"); assert not CALLS           # nothing to read before the talk: no model call yet
    talk = "배송 기사는 총 30명을 확보합니다. 야간 배송은 두 명이 맡습니다."
    assert post(client, "/api/talk/end", {"talk_id": "np", "text": talk}).status_code == 200
    s = wait(client, "np", lambda s: s["done"]); assert s["errors"] == [] and s["ended"] is True      # the real questions need a real model: measured in the PR
    assert post(client, "/api/talk/start", start("hp")).json()["proposal_missing"] is False

def test_chunks_in_order_once_each(client):
    chunk = lambda seq, text: post(client, "/api/talk/chunk", {"talk_id": "a1", "seq": seq, "text": text})
    r = chunk(0, "첫 조각입니다."); assert r.status_code == 409 and r.json()["code"] == "unknown_talk"
    post(client, "/api/talk/start", start())
    r = chunk(1, "둘째 조각입니다."); assert r.status_code == 409 and r.json() == {**r.json(), "code": "out_of_order", "expected_seq": 0}
    assert chunk(0, "첫 조각입니다.").json()["duplicate"] is False
    assert chunk(0, "첫 조각입니다.").json()["duplicate"] is True
    assert chunk(0, "내용이 바뀐 조각입니다.").json()["code"] == "seq_conflict"
    assert chunk(1, "둘째 조각입니다.").json()["next_seq"] == 2
    assert post(client, "/api/talk/chunk", {"talk_id": "a1", "seq": True, "text": "x"}).json()["code"] == "bad_seq"
    wait(client, "a1", lambda s: s["stage"] == "발표 듣는 중")
    lq = client.app.state.talks.talks["a1"].lq
    assert lq.said == ["첫 조각입니다.", "둘째 조각입니다."]                    # each piece heard exactly once, in order

def test_ending_twice_runs_the_after_talk_work_once(client):
    post(client, "/api/talk/start", start()); lq = client.app.state.talks.talks["a1"].lq; runs = []
    orig = lq.finish
    async def counted(text=None):
        runs.append(text); await orig(text, target=0)
    lq.finish = counted
    end = lambda text: post(client, "/api/talk/end", {"talk_id": "a1", "text": text})
    assert end("").json()["code"] == "no_talk"
    assert end("배송 기사는 서른 명입니다.").json()["duplicate"] is False
    assert end("배송 기사는 서른 명입니다.").json()["duplicate"] is True
    wait(client, "a1", lambda s: s["done"])
    assert end("배송 기사는 서른 명입니다.").json()["duplicate"] is True and len(runs) == 1
    assert end("다른 전사입니다.").json()["code"] == "ended"
    assert post(client, "/api/talk/chunk", {"talk_id": "a1", "seq": 0, "text": "늦은 조각"}).json()["code"] == "ended"

def test_a_failed_after_talk_run_can_be_sent_again(client):
    post(client, "/api/talk/start", start()); lq = client.app.state.talks.talks["a1"].lq; runs = []
    orig = lq.finish
    async def flaky(text=None):
        runs.append(1)
        if len(runs) == 1: raise RuntimeError("secret provider message sk-should-not-leak")
        await orig(text, target=0)
    lq.finish = flaky
    body = {"talk_id": "a1", "text": "배송 기사는 서른 명입니다."}
    post(client, "/api/talk/end", body); s = wait(client, "a1", lambda s: s["errors"])
    assert "sk-should-not-leak" not in json.dumps(s, ensure_ascii=False)
    assert post(client, "/api/talk/end", body).json()["duplicate"] is False
    wait(client, "a1", lambda s: s["done"]); assert len(runs) == 2

def test_materials_need_a_started_talk_and_an_empty_list_is_fine(client):
    row = {"id": "QM-001", "key": "k1", "type": "요건 경계", "question": "기준과 같은데 괜찮습니까?", "evidence_refs": [], "speech_ref": None}
    assert post(client, "/api/qa_materials", {"talk_id": "a1", "qa_materials": [row]}).json()["code"] == "unknown_talk"
    post(client, "/api/talk/start", start())
    assert post(client, "/api/qa_materials", {"talk_id": "a1", "qa_materials": []}).json()["received"] == 0
    r = post(client, "/api/qa_materials", {"talk_id": "a1", "qa_materials": [row, {"type": "모르는 종류"}]}).json()
    assert r["received"] == 1 and r["ignored"] == 1
    assert post(client, "/api/qa_materials", {"talk_id": "a1", "qa_materials": "x"}).status_code == 422

def test_oversized_and_broken_bodies_and_delete(client):
    assert client.post("/api/talk/chunk", content=b"x" * 2_100_000, headers=H).status_code == 413
    assert client.post("/api/talk/chunk", content=b"not json", headers=H).status_code == 400
    post(client, "/api/talk/start", start())
    assert client.delete("/api/talk/a1", headers=H).json()["ok"] is True
    assert client.get("/api/live_questions", params={"talk_id": "a1"}, headers=H).json()["code"] == "unknown_talk"

def test_the_service_loads_no_voice_or_local_model_library():
    code = ("import sys\nfor m in ('numpy','torch','faster_whisper','silero_vad','soundfile','livekit','supertonic'): sys.modules[m]=None\n"
            "import qa_lab.service.app, qa_lab.service.voice, qa_lab.service.speech, qa_lab.core.live_questions\nimport openai\nprint('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin"})
    assert r.stdout.strip() == "ok", r.stderr[-800:]

# the exact bodies the backend relay sends (feature/live-qa-relay, QaTalkClient.java), including its header spelling
def test_the_backend_relay_shapes_are_accepted(client):
    h = {"X-Qa-Token": TOKEN}; send = lambda path, body: client.post(path, json=body, headers=h)
    post(client, "/api/talk/start", start()); lq = client.app.state.talks.talks["a1"].lq
    piece = {"talk_id": "a1", "text": "배송 이야기를 시작합니다.", "start": 0.0, "end": 20.0}
    assert send("/api/talk/chunk", piece).json()["duplicate"] is False
    assert send("/api/talk/chunk", piece).json()["duplicate"] is True
    assert send("/api/talk/chunk", {**piece, "text": "다른 글"}).json()["code"] == "chunk_conflict"
    assert send("/api/talk/chunk", {"talk_id": "a1", "text": "x"}).json()["code"] == "bad_chunk"
    assert send("/api/talk/chunk", {**piece, "text": "기사는 서른 명입니다.", "start": 17.5, "end": 45.3}).status_code == 200      # overlapping audio, new text
    body = {"talk_id": "a1", "transcript": "배송 이야기를 시작합니다. 기사는 서른 명입니다.", "chunks": 2, "failed_chunks": 0, "skipped_chunks": 0}
    r = send("/api/talk/end", body).json(); assert r["ok"] and r["missing_pieces"] == 0
    assert send("/api/talk/end", body).json()["duplicate"] is True and lq.pool.talk_has_gaps is False

def test_with_pieces_missing_nothing_is_claimed_to_be_skipped(client):
    post(client, "/api/talk/start", start()); lq = client.app.state.talks.talks["a1"].lq
    r = post(client, "/api/talk/end", {"talk_id": "a1", "transcript": "배송 이야기를 시작합니다.", "failed_chunks": 1, "skipped_chunks": 1}).json()
    assert r["missing_pieces"] == 2 and lq.pool.talk_has_gaps is True
    omitted = {"kind": "짧게넘어감", "criterion": "", "proposal_quote": "배송 기사는 총 30명을 확보하여 운영합니다.", "talk_quote": "", "question": "발표에서 설명하지 않은 기사 확보 방법은 무엇입니까?"}
    assert lq.pool.add_checked([omitted], 1, "문장별 검수") == 0 and lq.pool.add({"questions": [omitted]}, 1, "보충 1") == 0
    assert post(client, "/api/talk/end", {"talk_id": "a1", "transcript": "x", "failed_chunks": -1}).json()["code"] == "bad_counts"

def test_the_start_command_keeps_the_body_of_an_upgrade_request():
    """The backend's Java HttpClient sends `Upgrade: h2c` over plain http. With uvicorn's default parser the body is lost."""
    import socket
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-m", "qa_lab.service"], env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin", "QA_TOKEN": TOKEN, "QA_PORT": str(port)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        body = b'{"talk_id":"nostart","text":"x","start":0,"end":1}'
        req = (f"POST /api/talk/chunk HTTP/1.1\r\nHost: x\r\nConnection: Upgrade, HTTP2-Settings\r\nUpgrade: h2c\r\nHTTP2-Settings: AAMAAABkAAQCAAAAAAIAAAAA\r\n"
               f"X-Qa-Token: {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body
        end = time.monotonic() + 15
        while True:
            try: c = socket.create_connection(("127.0.0.1", port), timeout=3); break
            except OSError:
                assert time.monotonic() < end; time.sleep(0.1)
        with c:
            c.sendall(req); got = b""
            while b"}" not in got:
                piece = c.recv(4096)
                if not piece: break
                got += piece
        assert b"unknown_talk" in got, got[-300:]
    finally: p.terminate(); p.wait(10)

def test_the_requests_of_pr_157_including_its_grown_resend(client):
    """QaTalkClient.java at e3ab4c2: start without llm/helper but with messages; a piece it could not confirm comes again as the same start with a later end."""
    h = {"X-Qa-Token": TOKEN}; send = lambda path, body: client.post(path, json=body, headers=h)
    r = send("/api/talk/start", {"talk_id": "a1", "rfp_text": "", "proposal_text": "배송 기사는 총 30명을 확보하여 운영합니다.", "messages": ["당일 배송을 지킨다"]}); assert r.status_code == 200
    assert send("/api/talk/chunk", {"talk_id": "a1", "text": "배송 이야기를 시작합니다.", "start": 0, "end": 12.4}).status_code == 200      # arrived, but the relay missed the answer
    assert send("/api/talk/chunk", {"talk_id": "a1", "text": "배송 이야기를 시작합니다. 기사는 서른 명입니다.", "start": 0, "end": 31.0}).status_code == 200
    wait(client, "a1", lambda s: s["stage"] == "발표 듣는 중"); time.sleep(0.2)
    assert client.app.state.talks.talks["a1"].lq.said == ["배송 이야기를 시작합니다.", "기사는 서른 명입니다."]
    assert send("/api/talk/end", {"talk_id": "a1", "text": "배송 이야기를 시작합니다. 기사는 서른 명입니다.", "failed_chunks": 0, "skipped_chunks": 0}).json()["missing_pieces"] == 0

def test_unused_tickets_per_talk_are_limited_and_a_deleted_talks_tickets_stop_working(client):
    post(client, "/api/talk/start", start("tk"))
    got = [post(client, "/api/talk/tk/ticket", {}).status_code for _ in range(7)]
    assert got[:5] == [200] * 5 and got[5:] == [429, 429]
    store = client.app.state.talks; assert len(store.tickets) == 5
    assert client.delete("/api/talk/tk", headers=H).status_code == 200 and not store.tickets

def test_a_deleted_talk_schedules_no_grading_when_its_connection_closes_late(client):
    post(client, "/api/talk/start", start("dl")); talk = client.app.state.talks.talks["dl"]
    assert client.delete("/api/talk/dl", headers=H).status_code == 200
    talk.finish_practice([{"question": "근거는 무엇입니까?", "answer": "측정했습니다."}])      # what the closing socket does
    assert talk.practices == 0 and talk.grading is None and not talk.tasks
    assert talk.run(asyncio.sleep(0)) is None                          # nothing new starts on a deleted talk
