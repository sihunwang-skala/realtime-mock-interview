"""Spoken bridges: varied, polite, never twice in a row, and the phrase spoken is the phrase whose audio was made ahead of time."""
import asyncio, random, re
from qa_lab.core.bridges import Bridges, POOLS
from qa_lab.core.engine import QAEngine, IJ_TEMPLATES
from qa_lab.core.llm import ScriptedLLM
from qa_lab.contracts import Question, Action, Assessment

def engine(seed=1):
    eng = QAEngine(ScriptedLLM(), [], interjection="off"); eng.keep_going = True; eng._bridges = Bridges(random.Random(seed)); return eng
def ask(eng, answer="배송 기사를 서른 명 두고 결원에 대비합니다.", action=Action.DEEPEN, assessment=None):
    async def run():
        out = ""
        async for _, tok in eng.plan_and_stream(answer, assessment or Assessment(), forced_action=action): out += tok
        return out.strip()
    return asyncio.run(run())
def ready(eng, gap="그 인원은 어떤 기준으로 정하셨습니까?"):
    q = Question("배송 인력은 어떻게 운영합니까?", Action.DEEPEN, None, 1.0, "passage", "", status="asked"); q.fu = {"deeper": gap}; eng.cur = q; eng.asked_texts = [q.text]; eng.followups = 0

def test_pools_are_varied_polite_and_do_not_praise_the_answer():
    for kind, phrases in POOLS.items():
        assert len(phrases) >= 4 and len(set(phrases)) == len(phrases), kind
        assert all(p.endswith(".") and re.search(r"(니다\.|니다\. .*니다\.|요\.)$", p) for p in phrases), kind
        assert not any(re.search(r"좋습니다|훌륭|맞습니다", p) for p in phrases), kind
    assert not any("잠시만" in p or "말씀 중에" in p for p in POOLS["check"] + POOLS["followup"] + POOLS["chain"])

def test_the_next_phrase_waits_until_it_is_spoken_and_never_repeats_at_once():
    b = Bridges(random.Random(3)); seen = []
    for _ in range(60):
        nxt = b.peek("followup"); assert b.peek("followup") == nxt                  # peeking does not draw again
        b.used(nxt); seen.append(nxt)
    assert all(a != c for a, c in zip(seen, seen[1:])) and len(set(seen)) == len(POOLS["followup"])

def test_the_spoken_follow_up_is_exactly_the_sentence_voiced_ahead():
    for seed in range(8):
        eng = engine(seed); ready(eng)
        ahead = f"{eng.lead_for(None)} {eng.canned_followup('')}"
        assert ahead in eng.canned_texts()
        assert ask(eng) == ahead
        assert eng.lead_for(None, depth=0) != ahead.split(" 그 인원")[0]             # a different first bridge next time

def test_after_the_answer_a_conflict_is_not_introduced_as_cutting_in():
    eng = engine(); ready(eng)
    said = ask(eng, action=Action.CHALLENGE, assessment=Assessment(contradictions=["RFP '120명' vs 답변 '80명'"]))
    assert any(said.startswith(p) for p in POOLS["check"]) and "말씀 중에" not in said

def test_cutting_in_uses_a_polite_opener_and_never_the_same_sentence_again():
    eng = engine(); eng.cur = Question("배송 인력은 어떻게 운영합니까?"); bodies = IJ_TEMPLATES["repetition"]
    first = asyncio.run(eng.make_interjection("repetition", "같은 말")); opener = next(p for p in POOLS["interject"] if first.startswith(p))
    assert first == f"{opener} {first[len(opener) + 1:]}" and first[len(opener) + 1:] in bodies
    eng.asked_texts.append(first)
    second = asyncio.run(eng.make_interjection("repetition", "같은 말"))
    assert second != first and not second.startswith(opener)
