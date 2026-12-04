"""Agent proactive interjection policies. I1 rule, I2 LLM, I3 hybrid (rule trigger -> LLM confirm)."""
from __future__ import annotations
import asyncio, math, os, re
from dataclasses import dataclass
from ..contracts import Requirement
from .answer_analyzer import repetition_ratio, numbers
from .llm import LLM
from .number_conflict import find_conflict
from .quantities import parse
from .question_queue import similarity

@dataclass
class Decision:
    interject: bool; reason: str = ""; kind: str = ""; policy: str = ""

def _unit(s): return parse(s)[0]
def _num(s): return parse(s)[1]
def _kw(t): return {(w[:2] if len(w) >= 3 else w) for w in re.findall(r"[가-힣A-Za-z]{2,}", t)}   # stem-ish: Korean particles differ (로그는/로그를)

_FINISHED = re.compile(r"(다|요|까|죠)[.?!]$")

def numeric_conflict(text: str, reqs: list[Requirement]) -> str | None:
    """Rule: the answer gives a different value for the SAME item as a requirement (see core/number_conflict.py)."""
    c = find_conflict(text, [(r.id, r.text) for r in reqs])
    return f"RFP({c[0]}) '{c[1]}' vs 답변 '{c[2]}'" if c else None

def prior_conflict(text: str, prior_answers: list[str]) -> tuple[str, str] | None:
    """(earlier value, value now) for the same item, or None."""
    c = find_conflict(text, [(str(i), p) for i, p in enumerate(prior_answers)])
    return (c[1], c[2]) if c else None

class RulePolicy:
    name = "I1_rule"
    def __init__(self, reqs, max_secs=75, rep_th=0.3, drift_th=0.04, min_secs=3, off_chars=60):     # off_chars: 90 -> 60 (the 14 s transcription window holds only ~75-93 chars at normal speed, so 90 was out of reach). All thresholds here are starting values, not research-based: tune with the 10-pair false-positive / catch rates.
        self.off_chars = off_chars; self.reqs = reqs; self.max_secs = max_secs; self.rep_th = rep_th; self.drift_th = drift_th; self.min_secs = min_secs
    doc_th = 0.18     # share of the speech's terms that appear anywhere in the documents; below it AND far from the question = off topic
    def _doc_share(self, partial: str) -> float:
        """An answer in other words than the question is still on topic when it talks about what the documents talk about."""
        if getattr(self, "_docs_of", None) is not self.reqs:
            self._docs_of = self.reqs; self._docs = set().union(set(), *[_kw(r.text) for r in self.reqs])
        k = _kw(partial)
        return len(k & self._docs) / len(k) if k else 1.0
    def triggers(self, partial: str, question: str, elapsed: float, prior_answers: list[str]) -> Decision:
        if elapsed < self.min_secs: return Decision(False, "too early", policy=self.name)
        c = numeric_conflict(partial, self.reqs)
        if c: return Decision(True, c, "contradiction_rfp", self.name)
        pc = prior_conflict(partial, prior_answers)
        if pc: return Decision(True, f"이전 답변 '{pc[0]}' vs 지금 '{pc[1]}'", "contradiction_prior", self.name)
        if repetition_ratio(partial) > self.rep_th: return Decision(True, "같은 설명 반복", "repetition", self.name)
        if len(partial) > self.off_chars and len(_kw(partial) & _kw(question)) / max(len(_kw(question)), 1) < 0.2 and elapsed > 8 and self._doc_share(partial) < self.doc_th:
            return Decision(True, "질문과 무관한 설명 지속", "off_topic", self.name)
        if self.max_secs and elapsed > self.max_secs: return Decision(True, f"{self.max_secs}s 초과", "overlong", self.name)      # None/0: off (the service cuts in on silence instead)
        return Decision(False, "", policy=self.name)
    def steady(self, d: Decision, question: str, elapsed: float) -> Decision:
        """"Off topic" is a judgement about a stretch of speech: it must hold on two partials in a row (3 s apart) before anyone is cut off."""
        prev = getattr(self, "_off", None)
        if d.interject and d.kind == "off_topic":
            if prev is None or prev[0] != question or not 0 < elapsed - prev[1] <= 8:
                self._off = (question, elapsed); return Decision(False, "off topic once: waiting for the next partial", policy=self.name)
        else: self._off = None
        return d
    async def decide(self, partial, question, elapsed, prior_answers): return self.steady(self.triggers(partial, question, elapsed, prior_answers), question, elapsed)

JSYS = """당신은 평가위원이 발표자의 답변 도중 끼어들어야 하는지 판단한다. JSON만: {"interject":bool,"kind":"contradiction_rfp|contradiction_prior|off_topic|repetition|unsupported|none","reason":"한 문장"}.
끼어들기는 명백한 모순/RFP 위반 주장/장시간 주제 이탈/반복일 때만 true. 말이 길어도 질문에 답하고 있으면 false. 판단이 애매하면 false."""

class LLMPolicy:
    name = "I2_llm"
    def __init__(self, llm: LLM, reqs, min_secs=3):
        self.llm = llm; self.reqs = reqs; self.min_secs = min_secs
    async def decide(self, partial, question, elapsed, prior_answers) -> Decision:
        if elapsed < self.min_secs: return Decision(False, "too early", policy=self.name)
        r = "\n".join(f"{x.id}: {x.text}" for x in self.reqs)
        d = await self.llm.json(JSYS, f"[RFP]\n{r}\n[이전 답변]\n{' / '.join(prior_answers)[-500:] or '없음'}\n[질문]\n{question}\n[진행 중인 답변 ({int(elapsed)}초)]\n{partial[-700:]}", 120)
        return Decision(bool(d.get("interject")), str(d.get("reason", "")), str(d.get("kind", "")), self.name)

class HybridPolicy:
    name = "I3_hybrid"
    def __init__(self, llm, reqs, **kw):
        self.rule = RulePolicy(reqs, **kw); self.llm = LLMPolicy(llm, reqs, min_secs=kw.get("min_secs", 3)); self.rule.name = "I3_hybrid"
    async def decide(self, partial, question, elapsed, prior_answers) -> Decision:
        t = self.rule.triggers(partial, question, elapsed, prior_answers)
        if not t.interject: return Decision(False, "no trigger", policy=self.name)
        if t.kind in ("contradiction_rfp", "contradiction_prior"):   # hard evidence -> no LLM needed
            t.policy = self.name; return t
        v = await self.llm.decide(partial, question, max(elapsed, self.llm.min_secs), prior_answers)
        v.policy = self.name; return v

class OffPolicy:
    name = "off"
    async def decide(self, *a, **k): return Decision(False, "disabled", policy="off")

_MUST = re.compile(r"말 것|하지 않|않을 것|금지|아니 된다|불가|할 것|해야|이어야|에만|만 (전체|확대|사용)|반드시|필수")

GUARD_SYS = """당신은 제안 평가위원이다. [필수 요건]과 발표자가 방금 한 말을 비교한다.
violation=true는 발표자가 요건이 금지한 것을 하겠다고 하거나, 요건이 요구한 것을 하지 않겠다고 분명히 말한 경우뿐이다.
조항에 "단, ~인 경우는 가능"처럼 예외가 있으면, 발표자가 그 예외에 해당한다고 말하지 않은 한 원칙을 적용한다.
요건을 지키겠다는 말, 요건을 언급하지 않은 말, 일부만 말한 것, 애매한 것, 받아쓰기 오류로 보이는 것(이름·지명·용어가 소리만 비슷하게 다른 것 포함)은 false다.
JSON만: {"violation":false,"requirement":"어긴 요건 원문 일부","quote":"어기는 발표자의 말을 글자 그대로"}"""

CONFIRM_SYS = """'어긴 것 같다'고 표시된 말을 발표자에게 묻기 전에 다시 확인한다. [요건]과 [발표자의 답변 전체]를 본다.
답변 전체로 볼 때 요건이 금지한 것을 하겠다고 했거나 요구한 것을 하지 않겠다고 분명히 말했을 때만 confirmed=true.
전체 기간이나 전체 계획 가운데 한 단계를 설명한 것, 요건을 지키는 방법을 말한 것, 앞뒤 말과 이어 보면 문제없는 것, 애매한 것은 false.
JSON만: {"confirmed":false}"""

class RequirementGuard:
    """Catches a broken requirement that has no differing number. A model call is made only when the speech touches a must / must-not
    sentence, and it runs beside the speech (never after 'answer done'), so it cannot slow the next question."""
    def __init__(self, llm, reqs):
        self.llm = llm; self.reqs = reqs; self.task = None; self.found = None; self.seen: set[str] = set(); self.key = None
        self.on_late = None        # called with a finding that arrives after its question is over (the answer was already ended with the button)
    def load(self, document: str):
        """Must / must-not clauses straight from the document's lines: the coarse sentence splitter drops short bullet rules of a long RFP."""
        lines = [re.sub(r"\s{2,}", " ", l).strip(" -•·‣▸※○●□■") for l in (document or "").split("\n")]
        clauses = []
        for i, l in enumerate(lines):
            if len(l) < 8 or not _MUST.search(l): continue
            prev = lines[i - 1] if i and lines[i - 1] and not re.search(r"[.)다음함]$", lines[i - 1]) and len(lines[i - 1]) > 15 else ""
            nxt = lines[i + 1] if i + 1 < len(lines) and len(l) > 25 and not re.search(r"(불가|필수|금지|것|함|음|[.)])$", l) else ""
            clauses.append(" ".join(x for x in (prev, l, nxt) if x)[:260])
        self.clauses = list(dict.fromkeys(clauses))
        df: dict[str, int] = {}
        for c in self.clauses:
            for w in _kw(c): df[w] = df.get(w, 0) + 1
        self._idf = {w: math.log(1 + len(self.clauses) / n) for w, n in df.items()}
    def musts_for(self, text: str, k: int = 10) -> list[str]:
        """Clauses that share 2+ terms with the speech; rare terms count more, long clauses do not win by length alone."""
        if getattr(self, "clauses", None) is None: self.load("\n".join(r.text for r in self.reqs))
        kw = _kw(text); hit = []
        for c in self.clauses:
            shared = kw & _kw(c)
            if len(shared) >= 2: hit.append((sum(self._idf.get(w, 1.0) for w in shared) / (1 + len(c) / 200), c))
        return [c for _, c in sorted(hit, key=lambda x: -x[0])[:k]]
    def reset(self, key):
        if key != self.key:
            self.key = key; self.task = None; self.found = None; self.seen = set()       # a check still running is left to finish: it reports through on_late
    def feed(self, partial: str):
        """Start a check for finished sentences not checked yet (one call at a time)."""
        if self.found or (self.task and not self.task.done()): return
        # only sentences that END like a Korean sentence: speech-to-text puts a period on a cut-off piece ("... 보내." before "지 않습니다"), which says the opposite
        new = [s for s in re.split(r"(?<=[.?!])\s+", partial.strip()) if len(s) > 12 and _FINISHED.search(s.rstrip()) and s not in self.seen]
        if not new: return
        musts = self.musts_for(" ".join(new))
        self.seen.update(new)
        if musts: self.task = asyncio.create_task(self._check(" ".join(new), musts, self.key))
    async def _check(self, said: str, musts: list[str], key=None):
        try:
            d = await self.llm.json(GUARD_SYS, "[필수 요건]\n" + "\n".join(f"- {m}" for m in musts) + f"\n\n[발표자의 말]\n{said}", 200)
        except Exception: return
        q = re.sub(r"[^가-힣A-Za-z0-9]", "", str((d or {}).get("quote", "")))
        if (d or {}).get("violation") is True and len(q) >= 6 and q in re.sub(r"[^가-힣A-Za-z0-9]", "", said):     # only with the speaker's own words as proof
            hit = {"requirement": str(d.get("requirement", ""))[:160], "quote": str(d.get("quote", ""))[:200]}
            if key == self.key: self.found = hit
            elif self.on_late and await self._confirmed(said, hit): self.on_late(hit)          # after the answer nobody waits: one more look first
    async def _confirmed(self, said: str, hit: dict) -> bool:
        try: d = await self.llm.json(CONFIRM_SYS, f"[요건]\n{hit['requirement']}\n\n[발표자의 답변 전체]\n{said}\n\n[표시된 말]\n{hit['quote']}", 60)
        except Exception: return False
        return (d or {}).get("confirmed") is True

class GuardedRulePolicy(RulePolicy):
    """Rules first (instant); then whatever the requirement check has found so far (never waited for)."""
    name = "I1_rule+guard"
    def __init__(self, llm, reqs, **kw):
        super().__init__(reqs, **kw); self.guard = RequirementGuard(llm, reqs)
    async def decide(self, partial, question, elapsed, prior_answers):
        self.guard.reset(question); self.guard.feed(partial)
        d = self.steady(self.triggers(partial, question, elapsed, prior_answers), question, elapsed)
        if d.interject and d.kind.startswith("contradiction"): return d
        if self.guard.found and elapsed >= self.min_secs:
            f, self.guard.found = self.guard.found, None
            return Decision(True, f"필수 요건과 다름: '{f['quote'][:60]}'", "contradiction_rfp", self.name)
        return d

def make_policy(name: str, llm, reqs):
    if name == "rule" and llm is not None:
        from .llm import helper_llm
        side = helper_llm(llm, "QA_GUARD_MODEL") or (llm if not getattr(llm, "local", True) else None)
        if side is not None: return GuardedRulePolicy(side, reqs)
    return {"off": lambda: OffPolicy(), "rule": lambda: RulePolicy(reqs), "llm": lambda: LLMPolicy(llm, reqs), "hybrid": lambda: HybridPolicy(llm, reqs)}[name]()
