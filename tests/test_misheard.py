"""A word that only sounds different is the transcription's mistake: not asked about. Figures and real differences still are. Made-up names."""
import asyncio
from qa_lab.core.live_questions import Pool, LiveQuestions
from qa_lab.core.misheard import Vocabulary, sounds_like

DOCS = "달빛시 민원 창구를 운영합니다. 달빛시 전산실 내부 서버에서 처리합니다. 상담사 두 명이 검토합니다. 상담사 교육을 진행합니다. 주강사와 보조강사를 둡니다. 보조강사 교육을 합니다."

def test_only_words_that_sound_alike_count_as_misheard():
    v = Vocabulary(DOCS)
    for heard in ("달비치", "달비씨"): assert v.misheard(f"{heard}에서 운영합니다") == {heard: "달빛시"}, heard
    for fine in ("달빛시의 창구", "주강사를 늘립니다", "외부 클라우드 서버에서", "상담원이 받습니다만", "교육생에게 안내합니다"):
        assert "달빛시" not in v.misheard(fine).values() and not {"클라우드", "교육생"} & set(v.misheard(fine)), fine
    assert not sounds_like("보조강사", "주강사") and not sounds_like("내부", "외부")

def test_ordinary_wording_is_never_taken_for_a_mishearing():
    docs = "근거를 연결한 자료입니다. 근거를 연결한 문서입니다. 답변하는 창구입니다. 답변하는 방식입니다."
    v = Vocabulary(docs)
    assert v.misheard("모든 질문에 근거를 연결할 계획이고 답변하겠다는 약속입니다") == {}
    q = "모든 질문에 근거를 연결할 인력은 어떻게 산정했으며 연결한 근거는 누가 확인합니까?"
    assert v.clean_question(q, "근거를 모두 연결합니다") == q                        # not in the transcript: never judged

def test_a_question_about_the_mishearing_is_dropped_and_a_figure_question_gets_the_right_spelling():
    v = Vocabulary(DOCS)
    said = "달비치 민원 창구를 운영합니다"
    assert v.clean_question("발표에서는 달비치라고 하셨는데 제안서의 달빛시와 어느 쪽이 맞습니까?", said) == ""
    assert v.clean_question("달비치 창구는 언제부터 운영하십니까?", said) == "달빛시 창구는 언제부터 운영하십니까?"
    got = v.clean_question("달비치 상담사는 6명이라 하셨는데 달빛시 제안서에는 2명입니다. 어느 쪽입니까?", said)
    assert got.startswith("달빛시 상담사는 6명") and "달비치" not in got

def test_the_pool_keeps_real_differences_and_drops_the_spelling_one():
    talk = "달비치 민원 창구를 운영합니다. 상담사 여섯 명이 검토합니다."
    pool = Pool([], "", DOCS, talk)
    def add(question, kind="불일치"): return pool.add({"questions": [{"kind": kind, "talk_quote": talk.split(". ")[0], "proposal_quote": "달빛시 민원 창구를 운영합니다.", "question": question}]}, 0.0, "검수")
    assert add("발표의 달비치와 제안서의 달빛시 가운데 어느 이름이 맞습니까?") == 0 and "받아쓰기" in pool.rejected[-1]["why"]
    assert add("발표에서는 상담사 6명, 제안서에서는 2명인데 어느 쪽이 맞습니까?") == 1

def test_the_three_ways_a_mishearing_slipped_through_are_closed():
    heard = "달비치 민원 창구를 운영합니다."
    pool = Pool([], "", DOCS, heard)
    asks = ["제안서와 발표에서 달비치라고 하셨는데 달빛이는 무엇인가요?",                  # the name in another form
            "발표에서 말씀하신 달비치는 무엇인가요?",                                     # asking what the misheard word is
            "달비치와 달빛시는 같은 곳을 뜻하시는 건가요?"]
    for text in asks:                                                                # no talk quote at all, as with many analysis-engine rows
        assert pool.add({"questions": [{"kind": "남은영역", "proposal_quote": "달빛시 민원 창구를 운영합니다.", "question": text}]}, 0.0, "분석 엔진 재료") == 0, text
        assert "받아쓰기" in pool.rejected[-1]["why"]
    assert pool.add({"questions": [{"kind": "핵심주장", "proposal_quote": "상담사 두 명이 검토합니다.", "question": "달비치 상담사 검토는 답변 오류를 어떻게 줄입니까?"}]}, 0.0, "발표 전") == 1
    assert pool.q[max(pool.q)]["question"] == "달빛시 상담사 검토는 답변 오류를 어떻게 줄입니까?"

def test_a_wrong_point_the_second_look_rejects_is_not_asked_in_any_form():
    async def none(s, u): return {}
    lq = LiveQuestions("", DOCS, none, none)
    said = "상담사 두 명이 검토합니다"; lq._hear(said + ".")
    assert lq.pool.add({"questions": [{"kind": "불일치", "talk_quote": said, "proposal_quote": "상담사 두 명이 검토합니다.", "question": "검토하는 사람의 호칭이 자료와 다른데 어느 쪽입니까?"}]}, 0.0, "검수") <= 1
    async def silent(s, u): return {}                                  # the check fails: neither asked nor thrown away
    lq.check = silent; asyncio.run(lq._confirm("재확인"))
    assert lq.askable() == [] and len(lq.pool.live()) == 1
    async def check(s, u): return {"verdicts": [{"n": 1, "confirmed": False, "why": "차이 없음", "soft_question": "검토 담당을 한 번 더 확인해 주시겠습니까?"}]}
    lq.check = check; asyncio.run(lq._confirm("재확인"))
    assert lq.askable() == [] and not any("한 번 더 확인" in q["question"] for q in lq.pool.live())
