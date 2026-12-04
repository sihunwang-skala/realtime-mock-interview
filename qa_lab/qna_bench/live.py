"""Live-pace experiment (not part of the product).
A: documents first, then the presentation arrives in real time the way the team's rehearsal page sends speech (cut at a pause after 15 s, 30 s at most);
   each chunk is ONE model call that makes new questions and re-checks the related open ones; one final call after the talk.
B: follow-up questions through the product engine's own rules, with the answer arriving in real time.
C: does a later remark close / narrow / keep a waiting question (model) and what the product's current rule does with the same case.
No answer key is read here."""
from __future__ import annotations
import argparse, asyncio, json, pathlib, re, threading, time
import qa_lab                                                   # noqa: F401  (loads ai/qa-lab/.env)
from .cloud import OpenAIBackend, Spend
from .common import Meter, BM25
from .data import Dataset, sentences, paragraphs
from .systems import RULES, CONSISTENCY, _context, _parse
from ..core.importance import _kw, reference_text, revise_plan, Finding as PlanFinding

SPS = 4.82          # Korean syllables per second INCLUDING pauses: Lee, Shin, Yoo & Kim (2017), 412 speakers, paragraph reading
MIN_S, MAX_S = 15.0, 30.0                                       # team code: SpeechChunks(minSec=15, maxSec=30, pause 0.7 s)
STT_DELAY = 1.0     # assumed seconds from the end of a chunk to its text (local Whisper small took up to 0.95 s for 27 s of audio)
UPDATE = """[대기 질문]이 주어지면, 새 발언이 각 질문을 어떻게 바꾸는지도 판단해 같은 JSON의 "updates" 배열에 넣는다. 새 발언과 상관없는 질문은 넣지 않는다.
status 기준: keep=같은 말을 반복했을 뿐 질문에 대한 설명이 없음. narrow=일부만 설명함(남은 부분만 묻는 좁힌 질문을 question에 쓴다).
resolved=근거까지 설명했거나 발표자가 스스로 정정해 문제가 없어짐. conflict=정정한다는 말 없이 다른 값을 말함.
형식: "updates":[{"id":1,"status":"keep|narrow|resolved|conflict","quote":"판단 근거가 된 새 발언 원문 한 문장","question":"narrow일 때만"}]"""

def syllables(s: str) -> int:
    return len(re.findall(r"[가-힣0-9]", s)) + len(re.findall(r"[A-Za-z]", s)) // 2

def chunk_schedule(transcript: str) -> list[dict]:
    t, cur, start, out = 0.0, [], 0.0, []
    def close():
        nonlocal cur, start
        if cur: out.append({"start": round(start, 1), "end": round(t, 1), "sentences": cur}); cur = []; start = t
    for s in sentences(transcript):
        d = syllables(s) / SPS
        if cur and t + d - start > MAX_S: close()
        cur.append(s); t += d
        if t - start >= MIN_S: close()
    close()
    return out

class LockedSpend(Spend):
    _lock = threading.RLock()
    def check(self, *a):
        with self._lock: return super().check(*a)
    def add(self, *a):
        with self._lock: return super().add(*a)
    def unconfirmed(self, *a):
        with self._lock: return super().unconfirmed(*a)

def norm(s: str) -> str: return re.sub(r"[^가-힣A-Za-z0-9]", "", s)

def related(open_q: list[dict], new: list[str], limit: int = 6) -> list[dict]:
    """Rule only (no model call): waiting questions that share 2+ key terms, or a number of 2+ digits, with the new speech."""
    k = set().union(*[_kw(s) for s in new]); nums = set(re.findall(r"\d[\d,.]+", " ".join(new))); scored = []
    for q in open_q:
        body = q["question"] + " " + q["utterance"]
        n = len(k & _kw(body)); m = len(nums & set(re.findall(r"\d[\d,.]+", body)))
        if n >= 2 or m: scored.append((n + 2 * m, q["id"], q))
    return [q for *_, q in sorted(scored, key=lambda x: (-x[0], x[1]))[:limit]]

def apply_updates(d: dict, bank: dict[int, dict], shown: set[int], spoken: str, at: float) -> list[dict]:
    log = []
    for u in (d.get("updates") or []) if isinstance(d, dict) else []:
        try: i = int(u.get("id"))
        except Exception: continue
        st = str(u.get("status", ""))
        if i not in shown or st not in ("keep", "narrow", "resolved", "conflict"): continue
        quote = str(u.get("quote", "")); grounded = bool(norm(quote)) and norm(quote) in norm(spoken)
        q = bank[i]; rec = {"id": i, "status": st, "quote": quote, "grounded": grounded, "at": at, "before": q["question"], "new_question": str(u.get("question", ""))}
        if st != "keep" and grounded:                           # a change without a real quote is ignored: the question stays
            if st == "narrow" and len(rec["new_question"]) >= 8: q["question"] = rec["new_question"]
            q["status"] = st
        log.append(rec)
    return log

async def part_a(model: str, ds: Dataset, name: str, transcript: str, backend: OpenAIBackend) -> dict:
    chunks = chunk_schedule(transcript); total = chunks[-1]["end"]; meter = Meter(model, cloud=backend)
    rfp_ix, ppt_ix = BM25(ds.rfp), BM25(ds.slides + ds.proposal); bank: dict[int, dict] = {}; log = []; rows = []
    t0 = time.monotonic()
    for n, c in enumerate(chunks):
        arrive = c["end"] + STT_DELAY
        await asyncio.sleep(max(0.0, arrive - (time.monotonic() - t0)))
        began = time.monotonic() - t0
        waiting = related([q for q in bank.values() if q["status"] != "resolved"], c["sentences"])
        user = f"[근거 문서 발췌]\n{_context(rfp_ix, ppt_ix, c['sentences'], 2, 2)}\n\n[검토할 발언]\n" + "\n".join(c["sentences"])
        if waiting: user += "\n\n[대기 질문]\n" + "\n".join(f"{q['id']}. {q['question']} (관련 발언: {q['utterance']})" for q in waiting)
        row = {"chunk": n + 1, "spoken_from": c["start"], "spoken_to": c["end"], "sentences": len(c["sentences"]), "arrived": round(arrive, 1), "waiting_checked": len(waiting)}
        try:
            d = await asyncio.to_thread(meter.json, "당신은 제안 발표를 심사하는 평가위원이다.\n" + RULES + "\n" + UPDATE, user)
            done = time.monotonic() - t0
            log += apply_updates(d, bank, {q["id"] for q in waiting}, " ".join(c["sentences"]), round(done, 1))
            new = [f for f in _parse(d, c["sentences"], "window")]
            for f in new:
                i = len(bank) + 1; bank[i] = {"id": i, "question": f.question, "utterance": f.utterance, "type": f.type, "source": f.source, "evidence": f.evidence, "status": "open", "ready_at": round(done, 1)}
            row.update(queued_s=round(began - arrive, 2), call_s=round(done - began, 2), done=round(done, 1), after_speech_s=round(done - c["end"], 2), new_questions=len(new))
        except Exception as ex:
            row.update(error=repr(ex)[:200])
        rows.append(row); print(f"[A {model}] chunk {n + 1}/{len(chunks)} {row.get('call_s')}s new={row.get('new_questions')} {row.get('error', '')}", flush=True)
    await asyncio.sleep(max(0.0, total - (time.monotonic() - t0)))
    ready_at_end = sum(q["ready_at"] <= total for q in bank.values())
    open_q = [q for q in bank.values() if q["status"] != "resolved"]; began = time.monotonic() - t0; final = {}
    user = "[발표 전사]\n" + transcript + "\n\n[대기 질문]\n" + "\n".join(f"{q['id']}. {q['question']} (관련 발언: {q['utterance']})" for q in open_q)
    try:
        d = await asyncio.to_thread(meter.json, CONSISTENCY + "\n" + UPDATE, user)
        done = time.monotonic() - t0
        log += apply_updates(d, bank, {q["id"] for q in open_q}, transcript, round(done, 1))
        extra = _parse(d, sentences(transcript), "consistency")
        for f in extra:
            i = len(bank) + 1; bank[i] = {"id": i, "question": f.question, "utterance": f.utterance, "type": f.type, "source": f.source, "evidence": f.evidence, "status": "open", "ready_at": round(done, 1)}
        final = {"call_s": round(done - began, 2), "done_after_end_s": round(done - total, 2), "open_checked": len(open_q), "new_questions": len(extra)}
    except Exception as ex:
        final = {"error": repr(ex)[:200]}
    print(f"[A {model}] final {final}", flush=True)
    return {"model": model, "transcript": name, "talk_s": total, "chunks": rows, "ready_at_talk_end": ready_at_end, "final": final, "questions": list(bank.values()), "updates": log,
            "usd": round(meter.usd, 5), "calls": meter.calls}

# ---------------- C: close / narrow / keep ----------------
CUT_CASES = [                       # (waiting question, the sentence that raised it, a LATER sentence, expected)
 ("고객 만족도 목표 4.5점의 근거는 무엇인가요?", "고객 만족도 목표는 4.5점입니다.", "다시 말씀드리면 고객 만족도 목표는 4.5점입니다.", "keep"),
 ("배송 시간을 30% 줄일 수 있다는 근거는 무엇인가요?", "배송 시간을 30% 줄이겠습니다.", "저희의 핵심 목표는 배송 시간 30% 단축입니다.", "keep"),
 ("상담 인력 12명은 어떻게 산정했나요?", "상담 인력은 12명을 배치합니다.", "말씀드린 대로 상담 인력 12명을 배치하겠습니다.", "keep"),
 ("고객 만족도 목표 4.5점의 근거는 무엇인가요?", "고객 만족도 목표는 4.5점입니다.", "만족도 목표는 작년 결과를 참고해서 정했습니다.", "narrow"),
 ("배송 시간을 30% 줄일 수 있다는 근거는 무엇인가요?", "배송 시간을 30% 줄이겠습니다.", "배송 시간은 시범 운영 경험을 바탕으로 줄일 수 있다고 봤습니다.", "narrow"),
 ("상담 인력 12명은 어떻게 산정했나요?", "상담 인력은 12명을 배치합니다.", "상담 인력은 예상 문의량을 고려해 정했습니다.", "narrow"),
 ("고객 만족도 목표 4.5점의 근거는 무엇인가요?", "고객 만족도 목표는 4.5점입니다.", "작년 만족도는 4.3점이었고, 대기 시간 개선으로 0.2점을 올린 시범 결과를 반영해 4.5점으로 잡았습니다.", "resolved"),
 ("상담 인력 12명은 어떻게 산정했나요?", "상담 인력은 12명을 배치합니다.", "하루 문의 960건을 한 사람당 80건씩 처리하는 기준으로 나누어 상담 인력 12명을 산정했습니다.", "resolved"),
 ("교육 인원을 300명이라고 하셨는데 자료의 350명과 어느 쪽이 맞나요?", "교육 인원은 300명입니다.", "아, 정정하겠습니다. 교육 인원은 자료대로 350명이 맞습니다.", "resolved"),
 ("고객 만족도 목표 4.5점의 근거는 무엇인가요?", "고객 만족도 목표는 4.5점입니다.", "고객 만족도는 4.8점을 달성하겠습니다.", "conflict"),
 ("상담 인력 12명은 어떻게 산정했나요?", "상담 인력은 12명을 배치합니다.", "상담 인력 9명이 모든 문의를 담당합니다.", "conflict"),
 ("서비스 출시를 3월로 잡은 이유는 무엇인가요?", "서비스는 3월에 출시합니다.", "서비스 출시는 6월로 예정하고 있습니다.", "conflict"),
]

def rule_cut(question: str, later: str) -> str:
    """What the product's current rule (revise_plan, 'criterion without basis' tier) does with the same case."""
    from types import SimpleNamespace
    q = SimpleNamespace(plan=PlanFinding(6, question, "", question, "평가기준", 10, topic=question), text=question, priority=0.9, status="pending", reason="")
    eng = SimpleNamespace(has_plan=True, queue=SimpleNamespace(pending=lambda: [q]))
    revise_plan(eng, later)
    return "resolved" if q.status == "resolved" else "keep"

async def part_c(model: str, backend: OpenAIBackend) -> dict:
    meter = Meter(model, cloud=backend); rows = []
    for n, (q, first, later, want) in enumerate(CUT_CASES):
        bank = {1: {"id": 1, "question": q, "utterance": first, "status": "open"}}
        picked = bool(related(list(bank.values()), [later]))
        before = meter.llm_s
        d = await asyncio.to_thread(meter.json, "당신은 제안 발표를 심사하는 평가위원이다.\n" + UPDATE + '\nJSON만: {"updates":[...]}', f"[검토할 발언]\n{later}\n\n[대기 질문]\n1. {q} (관련 발언: {first})")
        lg = apply_updates(d, bank, {1}, later, 0)
        got = bank[1]["status"] if bank[1]["status"] != "open" else "keep"
        rows.append({"case": n + 1, "expected": want, "model": got, "correct": got == want, "call_s": round(meter.llm_s - before, 2), "rule_selected_as_related": picked,
                     "product_rule": rule_cut(q, later), "narrowed_to": bank[1]["question"] if got == "narrow" else "", "raw": lg})
    print(f"[C {model}] {sum(r['correct'] for r in rows)}/{len(rows)}", flush=True)
    return {"model": model, "rows": rows, "usd": round(meter.usd, 5)}

async def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="data/qna_benchmark"); ap.add_argument("--transcript", default="presentation_06")
    ap.add_argument("--parts", default="a,c"); ap.add_argument("--out", required=True); ap.add_argument("--budget", type=float, default=3.0)
    a = ap.parse_args(argv)
    ds = Dataset(a.dataset); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    spend = LockedSpend(pathlib.Path(a.dataset) / "spend.json", a.budget); models = ["gpt-6-luna", "gpt-6.1-terra"]
    def backend(m, part): return OpenAIBackend(m, spend, out / f"cache_{part}_{m}")                   # a new folder per run: nothing is answered from an old cache
    for part in a.parts.split(","):
        if part == "a": res = await asyncio.gather(*[part_a(m, ds, a.transcript, ds.transcripts[a.transcript], backend(m, "a")) for m in models])
        else: res = await asyncio.gather(*[part_c(m, backend(m, "c")) for m in models])
        (out / f"part_{part}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"total recorded spend ${spend.d['usd']:.4f}", flush=True)

if __name__ == "__main__": asyncio.run(main())
