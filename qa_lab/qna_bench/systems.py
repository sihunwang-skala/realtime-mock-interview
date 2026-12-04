"""The systems under test. Every one receives ONLY the documents and one transcript, and returns raw candidate findings.
  rules          the product's current pre-Q&A planner (core/importance.py), unchanged
  queue_current  the product's current precomputed-queue path: QAEngine.ingest_segment per transcript paragraph, unchanged
  direct         one LLM call with all documents and the whole transcript
  rag            retrieval-grounded judge over small transcript windows
  two_track      rules (fast) + rag (deep)
  multi_agent    three specialised reviewers over the same windows, merged"""
from __future__ import annotations
import asyncio, re
from .common import Finding, Meter, BM25, snap_to_sentence
from .data import Dataset, sentences, paragraphs

TYPES = "violation(RFP 요건·규정 위반 가능) | mismatch(자료와 다른 값·내용) | arithmetic(합계·비율 계산이 안 맞음) | contradiction(앞선 발언과 충돌) | unsupported(자료에 없는 완료·검증·확약·성과 주장) | clarify(요건 충족 여부를 확인해야 함)"
RULES = f"""발표 전사의 [검토할 발언]에서 평가위원이 반드시 확인해야 할 문제만 찾는다.
문제 유형: {TYPES}
규칙:
- 근거 문서와 같은 말은 문제가 아니다. 문제가 없으면 빈 배열을 낸다.
- 발표자가 스스로 고쳐 말한 경우(예: "아", "죄송합니다" 뒤의 값, "최종 계획은")에는 마지막에 확정한 값만 판단한다. 폐기한 값은 문제가 아니다.
- 자료에 없다는 이유만으로 거짓이라고 단정하지 말고, 근거를 확인하는 질문을 한다.
- 질문은 한국어 한 문장, 한 가지만 묻고, 발표자의 값과 근거의 값을 함께 짚는다.
JSON만: {{"findings":[{{"quote":"문제가 있는 발언 원문 한 문장","type":"유형","source":"근거의 출처 표시(예: RFP p.3, PPT 2)","evidence":"근거 원문 일부","question":"질문"}}]}}"""

def _parse(d: dict, sents: list[str], by: str) -> list[Finding]:
    out = []
    for it in (d.get("findings") or []) if isinstance(d, dict) else []:
        if not isinstance(it, dict): continue
        q = str(it.get("question", "")).strip(); t = str(it.get("type", "clarify")).split("(")[0].strip().lower()
        if len(q) < 8: continue
        out.append(Finding(snap_to_sentence(str(it.get("quote", "")), sents), t, q, str(it.get("evidence", ""))[:300], str(it.get("source", ""))[:40], by=by))
    return out

# ---------- current product: rules planner ----------
def rules(ds: Dataset, name: str, transcript: str, meter: Meter, stream: bool = False):
    from ..core.importance import build_plan, split_materials, sentences as msent, _conflict
    def run(prefix: str) -> list[Finding]:
        text = ds.materials_text(prefix, name); plan = build_plan(text)
        talk = [s for m in split_materials(text) if m.type == "발표 전사" for s in msent(m.text)]
        pages = ds.rfp + ds.slides; out = []
        for x in plan:
            c = _conflict(x.ref, talk) if x.tier in (1, 4) and "발표에서는" in x.question else None     # which spoken sentence the mismatch came from
            src = next((p.id for p in pages if x.ref[:40] in p.text), "")
            typ = "mismatch" if x.tier in (1, 4) else "omission" if "누락" in x.reason else "clarify"
            out.append(Finding(c[2] if c else "", typ, x.question, x.ref, src, score=x.priority, by="rules"))
        return out
    if not stream: return run(transcript), {}
    sents = sentences(transcript); seen_q: set[str] = set(); final = []
    for i in range(3, len(sents) + 3, 3):
        final = run(" ".join(sents[:i])); seen_q |= {f.question for f in final}
    return final, {"transient_questions": len(seen_q - {f.question for f in final})}

# ---------- current product: precomputed queue from transcript segments ----------
def queue_current(ds: Dataset, name: str, transcript: str, meter: Meter, stream: bool = True):
    from ..core.engine import QAEngine
    from ..core.passage import apply_passage
    from ..core.importance import reference_text
    from ..data.rfp import REQS
    class Counted:                                  # same prompts as the product, counted through the benchmark meter
        local = True; name = "bench:" + meter.model
        async def json(self, system, user, max_tokens=300): return await asyncio.to_thread(meter.json, system, user, max_tokens, 8192)
        async def stream(self, system, user, max_tokens=120):
            yield "이 부분의 근거는 무엇인가요?"
    async def go():
        eng = QAEngine(Counted(), REQS, strategy="two_track", interjection="off")
        await apply_passage(eng, reference_text(ds.materials_text(transcript, name)))
        eng.queue.items.clear()                      # keep only what the transcript segments produce
        anchors = {}
        for para in paragraphs(transcript):
            r = await eng.ingest_segment(para)
            for qid in r["added"]: anchors[qid] = para
        return [Finding(anchors.get(q.id, ""), "clarify", q.text, q.evidence, "", score=q.priority, by="queue_current", resolved=q.status in ("resolved", "discarded")) for q in eng.queue.items if q.id in anchors]
    return asyncio.run(go()), {}

# ---------- direct LLM ----------
def direct(ds: Dataset, name: str, transcript: str, meter: Meter, stream: bool = False):
    docs = "\n\n".join(f"[{c.id}]\n{c.text}" for c in ds.rfp + ds.proposal + ds.slides)
    d = meter.json("당신은 제안 발표를 심사하는 평가위원이다.\n" + RULES.replace("[검토할 발언]", "[발표 전사]"), f"[근거 문서]\n{docs}\n\n[발표 전사]\n{transcript}", 2500, 49152)
    return _parse(d, sentences(transcript), "direct"), {}

# ---------- retrieval-grounded windows ----------
CORRECTION = re.compile(r"죄송합니다|정정|아니라|아니고|\d\s*[가-힣]{0,3},\s*아\s|최종 계획은|다시 말씀")
def _windows(sents: list[str], size: int = 3):
    return [sents[i:i + size] for i in range(0, len(sents), size)]

def _context(rfp_ix: BM25, ppt_ix: BM25, window: list[str], k_rfp: int, k_ppt: int, limit: int = 5200) -> str:
    """Retrieve per sentence (one sentence = one claim), then keep the best distinct chunks within the size limit."""
    picked, seen = [], set()
    ranked = [rfp_ix.top(s, k_rfp) for s in window] + [ppt_ix.top(s, k_ppt) for s in window]
    for depth in range(max(k_rfp, k_ppt)):
        for lst in ranked:
            if depth < len(lst) and lst[depth].id not in seen: seen.add(lst[depth].id); picked.append(lst[depth])
    out, n = [], 0
    for c in picked:
        t = f"[{c.id}]\n{c.text[:1400]}"
        if n + len(t) > limit: continue
        out.append(t); n += len(t)
    return "\n\n".join(out)

def _judge_windows(ds, transcript, meter, system, by, stream, k_rfp=2, k_ppt=2, window_size=3):
    sents = sentences(transcript); rfp_ix, ppt_ix = BM25(ds.rfp), BM25(ds.slides + ds.proposal); found = []; done = []
    for w in _windows(sents, window_size):
        ctx = _context(rfp_ix, ppt_ix, w, k_rfp, k_ppt)
        before = " ".join(done) if stream else " ".join(s for s in sents if s not in w)
        label = "앞선 발언" if stream else "나머지 발언"
        d = meter.json(system, f"[근거 문서 발췌]\n{ctx}\n\n[{label}(참고용)]\n{before[-3600:]}\n\n[검토할 발언]\n" + "\n".join(w), 650, 12288)
        new = [f for f in _parse(d, w, by) if f.utterance]
        if stream and any(CORRECTION.search(s) for s in w):          # a later correction resolves earlier findings about the corrected statement
            for f in found:
                if any(CORRECTION.search(s) and len(set(re.findall(r"[가-힣]{2,}", s)) & set(re.findall(r"[가-힣]{2,}", f.utterance))) >= 3 for s in w): f.resolved = True
        found += new; done += w
    return found

def rag(ds, name, transcript, meter, stream=False):
    return _judge_windows(ds, transcript, meter, "당신은 제안 발표를 심사하는 평가위원이다.\n" + RULES, "rag", stream), {}

def two_track(ds, name, transcript, meter, stream=False):
    fast, extra = rules(ds, name, transcript, meter, stream)
    return fast + _judge_windows(ds, transcript, meter, "당신은 제안 발표를 심사하는 평가위원이다.\n" + RULES, "rag", stream), extra

# ---------- minimum-cost design: judge each distinct window once, then one consistency pass per transcript ----------
def reuse_windows(transcript: str) -> list[list[str]]:
    """Three-sentence windows that restart at every paragraph, so an edit in one place does not shift all later windows."""
    return [w for p in paragraphs(transcript) for w in _windows(sentences(p), 3)]

CONSISTENCY = f"""발표 전사 전체를 읽고 [발표 안에서만] 확인되는 문제를 찾는다: 앞뒤 발언의 충돌, 합계·비율 계산 오류, 앞에서 말한 계획을 뒤에서 바꾼 경우.
스스로 고쳐 말한 경우에는 마지막 값만 판단한다. 문제가 없으면 빈 배열을 낸다. 질문은 한국어 한 문장, 한 가지만.
JSON만: {{"findings":[{{"quote":"문제가 있는 발언 원문 한 문장","type":"contradiction|arithmetic","evidence":"충돌하는 다른 발언","question":"질문"}}]}}"""

def reuse(ds, name, transcript, meter, stream=False):
    """Window judgements use the retrieved documents only (so identical windows are identical requests and are billed once)."""
    sents = sentences(transcript); rfp_ix, ppt_ix = BM25(ds.rfp), BM25(ds.slides + ds.proposal); found = []
    for w in reuse_windows(transcript):
        d = meter.json("당신은 제안 발표를 심사하는 평가위원이다.\n" + RULES, f"[근거 문서 발췌]\n{_context(rfp_ix, ppt_ix, w, 2, 2)}\n\n[검토할 발언]\n" + "\n".join(w), 650, 12288)
        new = [f for f in _parse(d, w, "window") if f.utterance]
        if stream:                                                  # arriving in order: a later correction closes earlier findings about the same statement
            for f in found:
                if any(CORRECTION.search(s) and len(set(re.findall(r"[가-힣]{2,}", s)) & set(re.findall(r"[가-힣]{2,}", f.utterance))) >= 3 for s in w): f.resolved = True
        found += new
    found += [f for f in _parse(meter.json(CONSISTENCY, "[발표 전사]\n" + transcript, 900, 12288), sents, "consistency") if f.utterance]
    return found, {}

AGENTS = {
 "budget": "당신은 예산·운영 규정 심사위원이다. 금액, 단가, 비율, 한도, 장비 구매·임차, 인력 배치, 운영 방식이 RFP 규정에 맞는지 본다.",
 "program": "당신은 교육과정·사업요건 심사위원이다. 목표 인원, 과정 구성, 차시, 지역 배분, 온라인·오프라인, 평가 기준이 RFP 필수요건에 맞는지 본다.",
 "facts": "당신은 사실·일관성 검증 심사위원이다. 발표자료와 다른 수치, 합계와 비율의 계산, 앞뒤 발언의 충돌, 근거 없는 완료·검증·확약 주장을 본다.",
}
def multi_agent(ds, name, transcript, meter, stream=False):
    out = []
    for key, persona in AGENTS.items():
        out += _judge_windows(ds, transcript, meter, persona + "\n자신의 전문 영역에 해당하는 문제만 보고한다.\n" + RULES, key, stream)
    return out, {}

SYSTEMS = {"reuse": reuse, "rules": rules, "queue_current": queue_current, "direct": direct, "rag": rag, "two_track": two_track, "multi_agent": multi_agent}
