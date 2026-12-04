"""The asking order: a core claim to open, a few wrong points, then claim -> figures -> doing / what sets it apart, weighted random
inside a tier. Made-up questions."""
import asyncio, collections
from qa_lab.core import engine as E
from qa_lab.core.live_questions import order, tier, draw_key, KINDS, clean_kind, sync_queue, SYS, FIRST_WRONG

def q(i, kind, points=0, quote=None, core=False):
    return {"id": i, "kind": kind, "rank": KINDS[kind], "points": points, "criterion": "", "ready_at": float(i), "core": core, "proposal_quote": quote or f"문장 {i}", "talk_quote": "", "question": f"{kind} {i}번 질문입니까?"}
def pool(**counts):
    out = []; i = 0
    for kind, n in counts.items():
        for _ in range(n): i += 1; out.append(q(i, kind))
    return out
ALL = pool(핵심주장=4, 수치근거=4, 실현가능성=2, 위험대응=1, 차별성=2, 새약속=1, 짧게넘어감=2, 남은영역=1, 불일치=4, 요건위반=1)

def test_a_claim_opens_then_at_most_three_wrong_points_then_the_flow():
    for seed in range(30):
        got = order(ALL, [], seed); t = [tier(x) for x in got]
        assert len(got) == len(ALL) and len({x["id"] for x in got}) == len(ALL)
        assert t[0] == "claim" and t[1:1 + FIRST_WRONG] == ["wrong"] * FIRST_WRONG and t[4:10] == ["claim", "claim", "number", "number", "action", "edge"]
        assert t[10:12] == ["wrong", "wrong"] and t[-3:] == ["rest"] * 3

def test_without_wrong_points_the_opening_counts_as_one_of_the_two_claims():
    got = [tier(x) for x in order(pool(핵심주장=4, 수치근거=4, 실현가능성=1, 차별성=1), [], 5)]
    assert got[:6] == ["claim", "claim", "number", "number", "action", "edge"] and got[6:8] == ["claim", "claim"]

def test_no_wrong_point_is_invented_and_one_never_opens_when_anything_else_exists():
    plain = order(pool(핵심주장=2, 수치근거=2), [], 3); assert [tier(x) for x in plain][0] == "claim" and "wrong" not in map(tier, plain)
    assert tier(order(pool(수치근거=1, 불일치=2), [], 1)[0]) == "number" and [tier(x) for x in order(pool(불일치=5), [], 1)] == ["wrong"] * 5

def test_inside_a_tier_the_order_varies_by_practice_leans_to_heavy_criteria_and_stays_put_within_one():
    items = [q(1, "핵심주장", 0), q(2, "핵심주장", 40), q(3, "핵심주장", 0), q(4, "핵심주장", 0)]
    firsts = collections.Counter(order(items, [], seed)[0]["id"] for seed in range(600))
    assert len(firsts) == 4 and firsts[2] > 2 * max(firsts[1], firsts[3], firsts[4]) and order(items, [], 7) == order(items, [], 7)
    core = [q(1, "수치근거"), q(2, "수치근거", core=True), q(3, "수치근거")]
    assert collections.Counter(order(core, [], s)[0]["id"] for s in range(600))[2] > 240

def test_the_same_quote_is_not_asked_twice_in_a_row_when_another_can_be():
    items = [q(1, "핵심주장", quote="가"), q(2, "핵심주장", quote="가"), q(3, "핵심주장", quote="나")]
    for seed in range(20):
        got = order(items, [], seed); assert got[0]["proposal_quote"] != got[1]["proposal_quote"] or got[0]["proposal_quote"] == "나"

def test_if_earlier_practices_took_the_claim_the_opening_is_still_not_a_wrong_point():
    from qa_lab.core.engine import QAEngine
    from qa_lab.core.llm import ScriptedLLM
    items = [q(1, "핵심주장"), q(2, "불일치"), q(3, "수치근거")]
    class Live:
        def askable(self, seed=0): return order(items, [], seed)
    e = QAEngine(ScriptedLLM(), [], strategy="two_track", interjection="rule"); e.asked_before = {items[0]["question"]}
    sync_queue(e, Live()); assert e.queue.pop().text == items[2]["question"]

def test_the_core_claim_kind_is_asked_for_and_follow_ups_narrow_step_by_step():
    assert clean_kind("핵심주장") == "핵심주장" and KINDS["핵심주장"] == 2 and "핵심주장:" in SYS and "왜, 어떻게" in SYS
    assert len(E.FU_DEPTH) == E.MAX_FU and E.FU_DEPTH[0].startswith("근거") and E.FU_DEPTH[2].startswith("예외")
