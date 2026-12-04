"""Experiment B: follow-up questions through the product engine's OWN rules while an answer arrives at speaking speed.
Mirrors the runtime: a partial transcript every 4 s (last 14 s of speech), speculation retried every 0.3 s, the unfinished one cancelled when
the answer ends, then fast_assess -> quick_verdict -> next_action -> plan_and_stream. The answers are sentences from a test transcript."""
from __future__ import annotations
import argparse, asyncio, json, pathlib, time
import qa_lab                                                   # noqa: F401
from .data import Dataset
from .live import SPS, syllables
from ..core.engine import QAEngine, MAX_FU
from ..core.llm import make_llm
from ..core.passage import PASSAGE_GEN_SYS, split_passage, MAX_CHARS
from ..core.importance import reference_text
from ..core.coverage import Coverage
from ..core.answer_analyzer import AnswerAnalyzer
from ..core.interjection import make_policy
from ..contracts import Requirement, Action, Assessment
from ..core.question_queue import Question

PARTIAL_EVERY, PARTIAL_WINDOW, PARTIAL_LAG, TAIL_STT = 4.0, 14.0, 0.5, 0.36          # lag and tail: assumed from earlier local Whisper records

CASES_FILE = pathlib.Path("data/qna_benchmark/live_followup_cases.json")     # sample-project sentences: kept in the git-ignored folder  # (question being answered, answer)
def load_cases() -> list:
    return [tuple(c) for c in json.loads(CASES_FILE.read_text())]

def build_engine(spec: str, passage: str) -> QAEngine:
    """Same wiring as passage.apply_passage, without the background question bank (so only follow-up calls are timed)."""
    eng = QAEngine(make_llm(spec), [], strategy="two_track", interjection="rule")
    text = passage[:MAX_CHARS]
    eng.all_reqs = [Requirement(f"G{i+1}", s[:300], 2) for i, s in enumerate(split_passage(text, 1500))]; eng._dfc = {}
    eng.reqs = [Requirement(f"P{i+1}", s[:300], 2) for i, s in enumerate(split_passage(text))]; eng.cov = Coverage(eng.reqs)
    eng.analyzer = AnswerAnalyzer(eng.fast, eng.reqs); eng.policy = make_policy("rule", eng.fast, eng.all_reqs); eng.gen_sys = PASSAGE_GEN_SYS
    if getattr(eng.policy, "guard", None) is not None: eng.policy.guard.load(text)
    eng.keep_going = True; eng._bank = {"qs": [], "done": True, "exhausted": True, "llm": None}; eng._bank_i = 0
    return eng

async def one(spec: str, passage: str, n: int, question: str, answer: str) -> dict:
    eng = build_engine(spec, passage); await eng.fast.warm()
    rule_flags = eng.fast_assess(answer).contradictions                         # what the product rule says as it is
    plain = eng.fast_assess
    def without_conflict(text):                                                 # EXPERIMENT ONLY: the false number-conflict rule would route most answers to a fixed sentence
        a_ = plain(text); a_.contradictions = []; return a_
    eng.fast_assess = without_conflict
    calls = []; orig = eng.fast.stream
    def counted(*a, **k):
        calls.append(time.monotonic()); return orig(*a, **k)
    eng.fast.stream = counted
    for i, t in enumerate(["도서 지역 학생의 참여는 어떻게 보장하시나요?", "예산은 어떤 기준으로 나누셨나요?"]):
        eng.queue.add(Question(t, Action.SWITCH, None, 0.5 - i * 0.01, "bank", ""))
    cur = Question(question, Action.DEEPEN, None, 1.0, "passage", "", status="asked"); eng.cur = cur; eng.asked_texts.append(question)
    eng.start_answer(cur)                                                       # prepared follow-up candidates, made while the person answers
    words = answer.split(); ends, acc = [], 0.0
    for w in words: acc += syllables(w) / SPS; ends.append(acc)
    length = ends[-1]; partial = ""; spec_ready = None; t0 = time.monotonic()
    while (now := time.monotonic() - t0) < length:
        tick = int(max(0.0, now - PARTIAL_LAG) // PARTIAL_EVERY) * PARTIAL_EVERY
        if tick > 0: partial = " ".join(w for w, e in zip(words, ends) if tick - PARTIAL_WINDOW < e <= tick)
        if partial: eng.speculate_followup(partial)
        if spec_ready is None and getattr(eng, "spec_fu", None): spec_ready = now
        await asyncio.sleep(0.1 if length - now < 0.3 else 0.3)
    if spec_ready is None and getattr(eng, "spec_fu", None): spec_ready = length
    candidates = dict(eng.followups_for(cur))
    for name in ("spec_task", "fu_task"):                                       # the runtime drops an unfinished follow-up when the answer ends
        t = getattr(eng, name, None)
        if t and not t.done(): t.cancel()
    press = time.monotonic(); await asyncio.sleep(TAIL_STT)
    a = eng.fast_assess(answer); v = eng.quick_verdict(answer, question); act = eng.next_action(v, a); spec_q = (getattr(eng, "spec_fu", None) or {}).get("q")
    fresh = eng.fresh_spec(answer); first = None; text = ""; before = len([c for c in calls if c >= press])
    async for got_act, tok in eng.plan_and_stream(answer, a, forced_action=act, verdict=v):
        first = first or time.monotonic() - press; text += tok; final = got_act
    full = time.monotonic() - press; live = len([c for c in calls if c >= press]) - before
    if fresh and fresh in text: source = "답변 중 만든 꼬리질문"
    elif any(c and c in text for c in candidates.values()): source = "미리 만든 꼬리질문 후보"
    elif live: source = "답변 뒤 새로 생성"
    elif eng.cur is not None and eng.cur.source == "bank": source = "준비된 다음 질문"
    else: source = "고정 문장"
    return {"case": n, "model": spec.split(":", 1)[1], "answer_s": round(length, 1), "verdict": v["verdict"], "action_planned": act.value, "action_done": final.value, "source": source,
            "tailored_ready_before_end_s": None if spec_ready is None else round(length - spec_ready, 1), "tailored_made_but_not_used": bool(spec_q and not fresh),
            "first_text_s": round(first, 2), "full_text_s": round(full, 2), "question": text.strip(), "why": eng.__dict__.get("spec_why", ""), "candidates": candidates, "tailored": spec_q, "product_rule_contradictions": rule_flags}

def chain_rule() -> list[str]:
    """The follow-up chain limit, straight from next_action: right answers keep deepening up to MAX_FU, then a new area."""
    out = []
    from types import SimpleNamespace
    for n in range(MAX_FU + 2):
        s = SimpleNamespace(followups=n)
        out.append(f"연속 {n}번 뒤: 맞음={QAEngine.next_action(s, {'verdict': '맞음'}, Assessment()).value}, 모름={QAEngine.next_action(s, {'verdict': '모름'}, Assessment()).value}")
    return out

async def run_model(spec: str, passage: str, out: list):
    for n, (q, ans) in enumerate(load_cases(), 1):
        try: r = await one(spec, passage, n, q, ans)
        except Exception as ex: r = {"case": n, "model": spec.split(":", 1)[1], "error": repr(ex)[:300]}
        out.append(r); print(f"[B {r['model']}] {n}/{len(load_cases())} {r.get('answer_s')}s {r.get('source')} first={r.get('first_text_s')} {r.get('error', '')}", flush=True)

async def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="data/qna_benchmark"); ap.add_argument("--transcript", default="presentation_06"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ds = Dataset(a.dataset); passage = reference_text(ds.materials_text(ds.transcripts[a.transcript], a.transcript))
    rows: list = []
    await asyncio.gather(*[run_model(f"openai:{m}", passage, rows) for m in ("gpt-6-luna", "gpt-6.1-terra")])
    pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(a.out) / "part_b.json").write_text(json.dumps({"chain": chain_rule(), "rows": rows}, ensure_ascii=False, indent=1))

if __name__ == "__main__": asyncio.run(main())
