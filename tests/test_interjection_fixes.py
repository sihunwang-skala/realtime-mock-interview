"""Found by the voice test: numbers said in words were missed, a cut-off sentence was read as its opposite, and a broken requirement
was asked about as if it were a number. Made-up sentences."""
import asyncio
from qa_lab.core.number_conflict import digits_from_words, find_conflict
from qa_lab.core.interjection import RequirementGuard
from qa_lab.core.engine import QAEngine, IJ_TEMPLATES
from qa_lab.core.llm import ScriptedLLM

def test_counts_said_in_words_become_digits_and_ordinary_words_stay():
    for said, want in (("화분 담당자 다섯 명", "화분 담당자 5 명"), ("점검 회의는 네 시간", "점검 회의는 4 시간"), ("우산 창구 열두 곳", "우산 창구 12 곳"),
                       ("담당자 팔십 명", "담당자 80명"), ("담당자 백오십 명", "담당자 150명"), ("수리비 십팔만 원", "수리비 18만원")):
        assert digits_from_words(said).replace(" ", "") == want.replace(" ", ""), said
    for same in ("한 번 더 말씀드리면", "한 가지 방법", "네, 시간 안에 하겠습니다", "이 시간에", "세 가지입니다", "사업 기간"):
        assert digits_from_words(same) == same, same

def test_a_wrong_count_said_in_words_is_found():
    refs = [("G1", "화분 관리 담당자는 12명을 배치한다.")]
    assert find_conflict("화분 관리 담당자는 다섯 명을 배치합니다.", refs) and not find_conflict("화분 관리 담당자는 열두 명을 배치합니다.", refs)

def test_a_cut_off_sentence_is_not_judged_until_it_ends():
    asked = []
    class Guard(RequirementGuard):
        def musts_for(self, text, k=10): asked.append(text); return []
    g = Guard(ScriptedLLM(), [])
    g.reset("q"); g.feed("처리는 모두 내부에서 합니다. 바깥 서비스로 개인 정보를 보내.")
    assert asked == ["처리는 모두 내부에서 합니다."]
    g.feed("처리는 모두 내부에서 합니다. 바깥 서비스로 개인 정보를 보내지 않습니다.")
    assert asked[-1] == "바깥 서비스로 개인 정보를 보내지 않습니다."

def test_a_broken_requirement_is_not_asked_about_as_a_number():
    def said(reason):
        return asyncio.run(QAEngine(ScriptedLLM(), [], strategy="two_track", interjection="rule").make_interjection("contradiction_rfp", "x", reason))
    req = said("필수 요건과 다름: '선물을 드립니다'")
    assert "선물을 드립니다" in req and "숫자" not in req and "어떻게 하신다는 뜻" in req          # says WHAT was caught, and does not ask about a number
    num = said("RFP(G1) '12명' vs 답변 '5명'")
    assert "'12명'" in num and "'5명'" in num and "하셨어요" in num and "어느 쪽이 맞나요" in num   # the two values, from the rule's own facts
    assert any(t in said("값을 읽지 못한 이유") for t in IJ_TEMPLATES["contradiction_rfp"])          # no facts to quote: the fixed sentence of that kind
