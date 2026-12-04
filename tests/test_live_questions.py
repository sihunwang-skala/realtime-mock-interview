"""Ranked questions in the app: queue order, analysis rows that are missing / late / repeated / wrong, and the helper-model choice. No model calls."""
import asyncio, json
from qa_lab.core import live_questions as LQ
from qa_lab.core.engine import QAEngine
from qa_lab.core.llm import ScriptedLLM, helper_llm
from qa_lab.contracts import Question, Action

RFP = "평가 항목\n서비스 설계 30점\n납품 계획 20점\n월 배송 물량은 880건 이상이어야 한다."
PROPOSAL = "월 배송 물량 목표는 800건으로 설정합니다.\n배송 기사는 총 30명을 확보하여 운영합니다."
CRIT = [("서비스 설계", 30), ("납품 계획", 20)]
ROW = {"id": "QM-003", "type": "RFP와 다른 제안", "question": "RFP는 880건 이상인데 제안서는 800건입니다.", "requirement_refs": [],
       "evidence_refs": [{"source": "제안서", "quote": "월 배송 물량 목표는 800건으로 설정합니다."}, {"source": "RFP", "quote": "월 배송 물량은 880건 이상이어야 한다."}], "speech_ref": {"said": False}}

def check_fn(use=True, gate=None):
    async def ask(system, user):
        if system == LQ.POLISH_SYS:
            if gate is not None: await gate.wait()
            return {"verdicts": [{"n": 1, "use": use, "criterion": "납품 계획", "proposal_quote": "", "question": "월 800건이 RFP의 880건 기준에 못 미치는데 어떻게 맞추시겠습니까?"}]}
        if system == LQ.VERIFY_SYS: return {"verdicts": [{"n": 1, "confirmed": True, "why": "기준 미달"}]}
        return {}
    return ask
async def nothing(system, user): return {}

def make(check=None):
    return LQ.LiveQuestions(RFP, PROPOSAL, nothing, check or check_fn(), crit=CRIT)
def seeded(lq):
    lq.pool.add({"questions": [{"kind": "수치근거", "criterion": "납품 계획", "proposal_quote": "배송 기사는 총 30명을 확보하여 운영합니다.", "question": "기사 30명이라는 규모는 어떤 근거로 산정하셨습니까?"}]}, 0, "발표 전")
    return lq
def engine(lq):
    eng = QAEngine(ScriptedLLM(), [], interjection="off"); eng.live = lq
    eng.queue.add(Question("지문의 핵심을 확인하는 첫 질문입니까?", Action.DEEPEN, None, 1.0, "passage", ""))
    return eng

def test_without_materials_the_ready_questions_are_asked():
    eng = engine(seeded(make()))
    q = eng.first_question()
    assert q.source == "live" and "30명" in q.text
    assert LQ.question_meta(q)["rank"] == 3 and LQ.question_meta(q)["points"] == 20

def test_materials_arriving_during_qa_are_asked_next_by_rank_and_not_twice():
    async def run():
        lq = seeded(make()); eng = engine(lq); first = eng.first_question()
        await lq.add_materials({"qa_materials": [ROW]})
        nxt = eng._pop_fresh()
        assert nxt.live["rank"] == 1 and nxt.live["material_id"] == "QM-003"
        await lq.add_materials({"qa_materials": [ROW]})                     # the same rows again
        assert len(lq.pool.live()) == 2
        rest = []
        while (q := eng._pop_fresh()) is not None: rest.append(q.text)
        assert first.text not in rest and nxt.text not in rest
    asyncio.run(run())

def test_slow_materials_never_block_and_are_not_held_by_the_talk_lock():
    async def run():
        gate = asyncio.Event(); lq = seeded(make(check_fn(gate=gate))); eng = engine(lq)
        async with lq.lock:                                                 # the after-talk work is running
            t = asyncio.create_task(lq.add_materials([ROW])); await asyncio.sleep(0.01)
            assert eng.first_question().live["rank"] == 3                   # asked without waiting for the rows
            gate.set(); await asyncio.wait_for(t, 1)
        assert eng._pop_fresh().live["rank"] == 1
    asyncio.run(run())

def test_rows_the_check_rejects_are_not_asked_and_bad_input_is_ignored():
    async def run():
        lq = seeded(make(check_fn(use=False))); await lq.add_materials([ROW])
        assert len(lq.pool.live()) == 1 and lq.material_log[0]["used"] is False
    asyncio.run(run())
    assert LQ.parse_materials("not json") == [] and LQ.parse_materials({"qa_materials": [{"type": "모르는 종류"}]}) == []
    assert len(LQ.parse_materials(json.dumps({"report": {"qa_materials": [ROW]}}))) == 1

def test_a_wrong_point_is_not_asked_before_its_second_look():
    lq = seeded(make())
    lq.pool.add({"questions": [{"kind": "요건위반", "criterion": "납품 계획", "proposal_quote": "월 배송 물량 목표는 800건으로 설정합니다.", "question": "배송 물량이 RFP 기준에 미달하는데 어떻게 하시겠습니까?"}]}, 0, "x")
    assert [q["rank"] for q in lq.askable()] == [3] and len(lq.ordered()) == 2

def test_a_failed_call_is_recorded_not_read_as_no_problem():
    async def broken(system, user): raise RuntimeError("503")
    async def run():
        lq = LQ.LiveQuestions(RFP, PROPOSAL, broken, broken, crit=CRIT); await lq.prepare()
        assert lq.errors and lq.status()["errors"]
    asyncio.run(run())

def test_user_questions_stay_ahead_of_ranked_ones():
    eng = engine(seeded(make())); eng.queue.add(Question("제가 직접 넣은 질문입니다, 답해 주시겠어요?", Action.SWITCH, None, 0.99, "user", ""))
    assert eng.first_question().source == "user"

def test_only_a_few_ranked_questions_are_voiced_ahead():
    lq = make()
    for i in range(10): lq.pool.q[i + 1] = {"id": i + 1, "rank": 3, "kind": "수치근거", "criterion": "", "points": 0, "core": False, "proposal_quote": f"근거 문장 {i}", "talk_quote": "", "question": f"{i}번 항목의 {'가나다라마바사아자차'[i]} 근거는 무엇입니까?", "status": "open", "ready_at": i}
    eng = engine(lq); texts = eng.canned_texts()
    assert sum("번 항목의" in t for t in texts) == 3

def test_helper_model_follows_the_users_choice(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real"); monkeypatch.delenv("QA_GUARD_MODEL", raising=False)
    class Main: local = False; name = "openai:gpt-6-luna"; helper = "same"
    assert helper_llm(Main(), "QA_GUARD_MODEL").model == "gpt-6-luna"
    Main.helper = "openai:gpt-6.1-terra"; assert helper_llm(Main(), "QA_GUARD_MODEL").model == "gpt-6.1-terra"
    class Local: local = True; name = "ollama:phi4-mini:3.8b"; helper = "same"
    assert helper_llm(Local(), "QA_GUARD_MODEL") is None

def test_a_mislabelled_kind_keeps_the_question_but_never_accuses():
    assert LQ.clean_kind("차별성 1개") == "차별성" and LQ.clean_kind("") == "남은영역" and LQ.clean_kind("불일치 의심") == "남은영역"

def test_a_row_the_check_skipped_is_asked_about_again():
    calls = []
    async def ask(system, user):
        if system == LQ.POLISH_SYS:
            calls.append(1)
            return {"verdicts": []} if len(calls) == 1 else await check_fn()(system, user)
        return await check_fn()(system, user)
    async def run():
        lq = make(ask); await lq.add_materials([ROW])
        assert len(calls) == 2 and lq.material_log[0]["used"] is True
    asyncio.run(run())

def test_the_final_transcript_replaces_the_pieces_but_a_fragment_does_not():
    async def run():
        for final, expected in (("기사는 스무 명입니다. 물량은 칠백 건입니다. 감사합니다.", "감사합니다"), ("네.", "기사는")):
            lq = make(); await lq.feed("기사는 스무 명입니다. 물량은 칠백 건입니다."); await lq.finish(final, target=0)
            assert expected in lq.talk
    asyncio.run(run())

def test_one_arithmetic_slip_is_asked_once_but_different_conflicts_stay():
    a = "총 목표 900건 중 상반기 520건과 하반기 360건의 합계가 880건인 이유는 무엇입니까?"
    b = "상반기 520건과 하반기 360건을 합치면 880건인데 어떻게 설명하시겠습니까?"
    c = "제안서의 총 900건과 발표의 총 750건 중 어느 쪽입니까?"
    assert LQ.same_wrong_point(a, b) and not LQ.same_wrong_point(a, c)

def test_the_same_violation_of_the_same_sentence_is_not_asked_twice():
    lq = make(); base = {"kind": "요건위반", "criterion": "납품 계획", "proposal_quote": "월 배송 물량 목표는 800건으로 설정합니다."}
    lq.pool.add({"questions": [{**base, "question": "물량 목표가 기준에 못 미치는데 어떻게 하시겠습니까?"}]}, 0, "a")
    lq.pool.add({"questions": [{**base, "question": "RFP 하한을 맞추기 위한 보완 계획은 무엇입니까?"}]}, 0, "b")
    assert len(lq.pool.live()) == 1

def test_a_boundary_row_that_repeats_our_risk_question_is_merged():
    lq = make(); q = "월 배송 물량 목표는 800건으로 설정합니다."
    lq.pool.add({"questions": [{"kind": "위험대응", "criterion": "납품 계획", "proposal_quote": q, "question": "800건 목표에 여유가 없는데 미달에는 어떻게 대비하십니까?"}]}, 0, "a")
    lq.pool.add_checked([{"kind": "위험대응", "criterion": "납품 계획", "proposal_quote": q, "talk_quote": "", "material_id": "QM-009", "question": "목표 800건이 기준선인데 이탈이 생기면 어떻게 관리하시겠습니까?"}], 1, "b")
    assert len(lq.pool.live()) == 1 and lq.pool.live()[0]["material_id"] == "QM-009"

KEY = "altdoc|sample|880"
DOC = {**ROW, "key": KEY, "speech_ref": None, "said_at": None, "stage": "documents"}
SAID = "월 배송 물량은 팔백 건으로 잡았습니다."
def report_row(new_id="QM-007"):                      # in the report the id is renumbered and what was said is added
    return {**ROW, "id": new_id, "key": KEY, "speech_ref": {"said": True, "quote": SAID}}

def test_the_report_row_with_the_same_key_adds_the_speech_and_is_not_asked_again():
    async def run():
        lq = seeded(make()); eng = engine(lq); await lq.add_materials({"stage": "documents", "qa_materials": [DOC]})
        eng.first_question(); asked = eng.cur if eng.cur.live["material_key"] == KEY else eng._pop_fresh(); eng._asked(asked)
        assert asked.live["material_key"] == KEY and not asked.live["talk_quote"]
        await lq.feed(SAID); await lq.add_materials({"qa_materials": [report_row()]})
        same = [q for q in lq.pool.q.values() if q["material_key"] == KEY]
        assert len(same) == 1 and same[0]["talk_quote"] == SAID and len(lq.material_log) == 1
        while (q := eng._pop_fresh()) is not None: assert q.live["material_key"] != KEY
    asyncio.run(run())

def test_the_report_may_arrive_while_the_document_row_is_still_being_read():
    async def run():
        gate = asyncio.Event(); lq = make(check_fn(gate=gate)); await lq.feed(SAID)
        first = asyncio.create_task(lq.add_materials([DOC])); await asyncio.sleep(0.01)
        await lq.add_materials([report_row()]); gate.set(); await asyncio.wait_for(first, 1)
        same = [q for q in lq.pool.q.values() if q["material_key"] == KEY]
        assert len(same) == 1 and same[0]["talk_quote"] == SAID
    asyncio.run(run())

def test_the_same_id_with_another_key_is_another_row():
    rows = LQ.parse_materials([DOC, {**DOC, "key": "altdoc|other|30"}, {**ROW}])
    assert len({r["key"] for r in rows}) == 3

def test_engine_fetch_uses_only_the_configured_address_and_fails_softly(monkeypatch):
    import httpx
    from qa_lab.core.engine_client import fetch_document_materials
    seen = []
    def handle(request):
        seen.append((str(request.url), request.headers.get("x-engine-token")))
        return httpx.Response(200, json={"stage": "documents", "qa_materials": [DOC]}) if "abc123" in str(request.url) else httpx.Response(404)
    async def get(pid):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as c: return await fetch_document_materials(pid, c)
    monkeypatch.delenv("ENGINE_URL", raising=False)
    for bad_pid, env in (("abc123", None), ("../secret", "http://engine.test"), ("zzz", "http://engine.test")):
        if env: monkeypatch.setenv("ENGINE_URL", env)
        try: asyncio.run(get(bad_pid)); assert False
        except ValueError: pass
    monkeypatch.setenv("ENGINE_TOKEN", "t-for-test")
    assert len(asyncio.run(get("abc123"))["qa_materials"]) == 1
    assert seen[-1] == ("http://engine.test/api/projects/abc123/qa_materials", "t-for-test")

def test_a_stalled_request_gets_a_second_copy_and_the_first_answer_wins():
    async def run():
        calls = []; notes = []
        async def make():
            calls.append(1)
            if len(calls) == 1: await asyncio.sleep(30)
            return "second"
        assert await asyncio.wait_for(LQ.hedged(make, after=0.05, note=notes.append), 2) == "second" and len(calls) == 2 and notes
        calls.clear()
        async def quick():
            calls.append(1); return "only"
        assert await LQ.hedged(quick, after=0.05) == "only" and len(calls) == 1
        calls.clear()
        async def rejected():
            calls.append(1); raise ValueError("unsupported reasoning_effort")
        try: await LQ.hedged(rejected, after=0.05); assert False
        except ValueError: assert len(calls) == 1
    asyncio.run(run())

def test_speech_that_arrives_before_the_talk_text_is_attached_later():
    async def run():
        lq = make(); await lq.add_materials([DOC]); await lq.add_materials([report_row()])
        q = next(q for q in lq.pool.q.values() if q["material_key"] == KEY); assert not q["talk_quote"]
        await lq.feed(SAID)
        assert q["talk_quote"] == SAID
    asyncio.run(run())

def test_a_question_with_a_missing_verb_is_made_whole_or_not_asked_and_a_failed_check_leaves_it():
    lq = make()
    for text, quote in (("찾은 근거도 상담사에게 하는 이유는 무엇입니까?", "배송 기사는 총 30명을 확보하여 운영합니다."), ("기사 30명은 어떤 기준으로 정하셨습니까?", "배송 기사는 총 30명을 확보하여 운영합니다."),
                        ("물량 목표는 이렇게 잡고 그리고 인력은 어떻게 하는지", "월 배송 물량 목표는 800건으로 설정합니다.")):
        assert lq.pool.add({"questions": [{"kind": "수치근거", "criterion": "납품 계획", "proposal_quote": quote, "question": text}]}, 0.0, "t") == 1, text
    by_text = {q["question"]: q for q in lq.pool.live()}
    async def silent(s, u): return {}                                   # the check fails: nothing changes, looked at again next time
    lq.check = silent; asyncio.run(lq._read_check("t"))
    assert len(lq.pool.live()) == len(by_text) and not any(q.get("form_checked") for q in lq.pool.live())
    async def check(s, u):
        assert s == LQ.FORM_SYS and "하는 이유" in u
        return {"forms": [{"n": 1, "ok": False, "fixed": "찾은 근거를 상담사에게 제공하는 이유는 무엇입니까?"}, {"n": 2, "ok": True, "fixed": ""}, {"n": 3, "ok": False, "fixed": ""}]}
    ids = list(by_text.values()); lq.check = check; asyncio.run(lq._read_check("t"))
    live = {q["id"]: q for q in lq.pool.live()}
    assert live[ids[0]["id"]]["question"] == "찾은 근거를 상담사에게 제공하는 이유는 무엇입니까?"
    assert live[ids[1]["id"]]["question"] == "기사 30명은 어떤 기준으로 정하셨습니까?" and ids[2]["id"] not in live      # whole kept, cut-off one not asked

def test_for_work_nobody_waits_on_the_model_orders_bm25_candidates_and_any_failure_gives_the_plain_view():
    rfp = "\n".join(f"항목 {i} 요구사항: {'보안' if i % 7 == 0 else '일정'} 관련 내용 문장입니다 " * 3 for i in range(120))
    view = LQ.RfpView(rfp); assert view.ix is not None
    async def good(system, user):
        assert system.startswith("[질문]에 답하거나")
        return {"order": [2, 1]}
    out = asyncio.run(LQ.pick_view(view, good, "보안 요구사항은 무엇입니까"))
    assert out.count("[RFP ") == 2
    async def broken(system, user): raise RuntimeError("down")
    assert asyncio.run(LQ.pick_view(view, broken, "보안 요구사항은 무엇입니까")) == view("보안 요구사항은 무엇입니까")
    async def junk(system, user): return {"order": ["x", 99]}
    assert asyncio.run(LQ.pick_view(view, junk, "보안 요구사항은 무엇입니까")) == view("보안 요구사항은 무엇입니까")
    short = LQ.RfpView("짧은 RFP"); assert asyncio.run(LQ.pick_view(short, good, "무엇")) == "짧은 RFP"
