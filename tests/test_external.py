"""Outside research for the external advisor: what may leave, what counts as a source, what may be asked, and how it joins the question pool
and the report. Made-up documents and papers; no network."""
import asyncio, json
import httpx
from qa_lab.core import external as X
from qa_lab.core import live_questions as LQ
from qa_lab.core import qa_report as QR

DOCS = "푸른마을 화분 관리 사업입니다. Greenbox 장비로 AI 점검을 합니다."
def test_only_a_generic_english_topic_may_be_sent():
    assert X.safe_query("automated plant monitoring false alarm rate", DOCS) == "automated plant monitoring false alarm rate"
    assert X.safe_query("AI chatbot hallucination mitigation methods", DOCS)                           # ordinary field words are fine
    for bad in ("푸른마을 plant monitoring system", "Greenbox device plant monitoring accuracy", "plant monitoring with 12 workers", "plants", "a b c d e f g h i", "plant; DROP monitoring system now"):
        assert X.safe_query(bad, DOCS) is None, bad

ABSTRACT = "We study automated monitoring. " * 4 + "False alarms rose sharply when sensors were not recalibrated each month. " + "More work is needed. " * 4
def work(**more):
    words = ABSTRACT.split(); inv = {}
    for i, w in enumerate(words): inv.setdefault(w, []).append(i)
    return {"title": "Monitoring study", "publication_year": 2022, "doi": "https://doi.org/10.0/x", "cited_by_count": 55, "is_retracted": False, "abstract_inverted_index": inv,
            "primary_location": {"source": {"type": "journal", "display_name": "Journal of Tests"}}, "authorships": [{"author": {"display_name": "A. Kim"}}], **more}

def test_only_published_cited_unretracted_papers_count():
    assert X.trusted(work())["venue"] == "Journal of Tests"
    for bad in ({"is_retracted": True}, {"doi": None}, {"cited_by_count": 3}, {"primary_location": {"source": {"type": "repository"}}}, {"abstract_inverted_index": None}):
        assert X.trusted(work(**bad)) is None, bad

PROPOSAL = "화분 점검은 자동 센서로 합니다.\n담당자는 매주 기록을 확인합니다.\n고장 난 화분은 하루 안에 교체합니다.\n점검 결과는 달마다 보고서로 남깁니다."
CLAIM = "화분 점검은 자동 센서로 합니다."
QUOTE = "False alarms rose sharply when sensors were not recalibrated each month."
GOOD = {"use": True, "paper": 1, "paper_quote": QUOTE, "finding": "매달 다시 보정하지 않으면 오경보가 늘었다.", "question": "관련 연구에서는 센서를 보정하지 않으면 오경보가 늘었다고 보고합니다. 자동 점검의 보정은 어떻게 하실 계획입니까?", "kind": "위험대응"}
def test_a_question_needs_the_papers_own_sentence_and_the_proposals():
    papers = [X.trusted(work())]
    q, why = X.checked_question(GOOD, CLAIM, papers, PROPOSAL, "q")
    assert q and q["rank"] == 2 and q["external"]["doi"] and q["external"]["paper_quote"] == QUOTE and "abstract" not in q["external"]
    for change, claim in (({"use": False}, CLAIM), ({"paper": 9}, CLAIM), ({"paper_quote": "Sensors never fail in any building at all."}, CLAIM), ({"question": "센서 보정은 어떻게 하실 계획입니까?"}, CLAIM),
                          ({"question": "관련 연구에서는 오경보가 40% 늘었다고 합니다. 어떻게 하실 계획입니까?"}, CLAIM), ({}, "자료에 없는 주장을 지어낸 문장입니다.")):
        assert X.checked_question({**GOOD, **change}, claim, papers, PROPOSAL, "q")[0] is None, change

class Client:
    sent: list = []
    async def get(self, url, params=None, headers=None, timeout=None):
        Client.sent.append(params["search"])
        class R:
            def raise_for_status(self): pass
            def json(self): return {"results": [work()]}
        return R()


async def _nothing(system, user): return {}

def _lq(gen):
    lq = LQ.LiveQuestions("", PROPOSAL, gen, _nothing, crit=[]); lq.external = True; return lq

def _client(works):
    return httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"results": works})))

def test_an_outside_question_joins_the_pool_owned_by_the_external_advisor_with_its_source():
    async def gen(system, user):
        if system == X.TOPIC_SYS: return {"topics": [{"proposal_quote": CLAIM, "query": "automated plant monitoring false alarm rate"}]}
        if system == X.ASK_SYS: return GOOD
        return {}
    lq = _lq(gen)
    assert asyncio.run(X.run_external(lq, _client([work()]))) == 1
    row = next(q for q in lq.pool.live() if q.get("external"))
    assert row["evaluator"] == "external" and row["made_by"] == "external" and row["rank"] == 2
    assert row["external"]["doi"] == "https://doi.org/10.0/x" and row["external"]["paper_quote"] == QUOTE
    view = QR._paper(row["external"]); assert view["title"] == "Monitoring study" and "abstract" not in view

def test_no_network_no_paper_or_a_query_that_may_not_leave_adds_nothing_and_never_raises():
    async def gen(system, user):
        if system == X.TOPIC_SYS: return {"topics": [{"proposal_quote": CLAIM, "query": "푸른마을 plant monitoring system"}, {"proposal_quote": CLAIM, "query": "automated plant monitoring false alarm rate"}]}
        return GOOD
    def broken(request): raise httpx.ConnectError("no route")
    lq = _lq(gen)
    assert asyncio.run(X.run_external(lq, httpx.AsyncClient(transport=httpx.MockTransport(broken)))) == 0
    assert asyncio.run(X.run_external(lq, _client([]))) == 0 and not any(q.get("external") for q in lq.pool.live())

def test_the_switch_decides_whether_the_advisor_step_runs_with_the_agents():
    from qa_lab.core import panel
    ran = []
    async def fake(lq): ran.append(1); return 0
    orig = X.run_external; X.run_external = fake
    try:
        for flag in (False, True):
            lq = _lq(_nothing); lq.external = flag; ran.clear(); asyncio.run(panel.all_agents(lq)); assert bool(ran) is flag
    finally: X.run_external = orig


def test_the_opening_words_change_from_question_to_question_and_a_recent_paper_says_recent():
    q = "관련 연구에서는 센서를 보정하지 않으면 오경보가 늘었다고 보고합니다. 어떻게 하실 계획입니까?"
    said = [X.spoken_opener(q, 2020, k, now_year=2026) for k in range(3)]
    assert len(set(said)) == 3 and all(x.endswith(q.split("관련 연구에서는", 1)[1]) for x in said)
    assert X.spoken_opener(q, 2025, 0, now_year=2026).startswith("최근 연구를 보면") and not X.spoken_opener(q, 2025, 1, now_year=2026).startswith("최근")
    other = "센서 보정은 어떻게 하실 계획입니까?"; assert X.spoken_opener(other, 2025, 0, now_year=2026) == other
