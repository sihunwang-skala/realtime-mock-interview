"""Shared pieces for all systems: counted LLM calls (local, temperature 0, fixed seed), retrieval, de-duplication, ranking."""
from __future__ import annotations
import json, math, re, time, httpx
from collections import Counter
from dataclasses import dataclass, field, asdict
from ..core.llm import parse_json
from ..core.question_queue import similarity

@dataclass
class Finding:
    utterance: str            # the transcript sentence the finding is about ("" = not tied to one sentence, e.g. an omission)
    type: str                 # violation | mismatch | arithmetic | contradiction | unsupported | omission | clarify
    question: str
    evidence: str = ""
    source: str = ""          # "RFP p.4" / "PPT 9"
    score: float = 0.0
    by: str = ""
    resolved: bool = False

SEVERITY = {"violation": 5.0, "contradiction": 4.5, "arithmetic": 4.4, "mismatch": 4.2, "unsupported": 3.5, "omission": 2.0, "clarify": 1.5}

class Meter:
    def __init__(self, model: str, url: str = "http://localhost:11434", cloud=None):
        self.model = model; self.url = url; self.cloud = cloud; self.cached_calls = 0; self.usd = 0.0; self.usd_logical = 0.0; self.calls = 0; self.prompt_tokens = 0; self.out_tokens = 0; self.llm_s = 0.0; self.errors = 0
        self.c = httpx.Client(timeout=900)
    def json(self, system: str, user: str, max_tokens: int = 700, num_ctx: int = 8192) -> dict:
        if self.cloud is not None:                         # errors (and the spending cap) are NOT swallowed: a silent failure would look like "no problem found"
            from .cloud import PRICE
            r = self.cloud.call(system, user); self.calls += 1; self.cached_calls += r["cached"]; self.usd += r["usd"]
            pi, po = PRICE[self.cloud.model]; self.usd_logical += (r["prompt_tokens"] * pi + r["output_tokens"] * po) / 1e6      # cost of this session without reuse
            self.prompt_tokens += r["prompt_tokens"]; self.out_tokens += r["output_tokens"]; self.llm_s += r["seconds"]
            return parse_json(r["text"])
        t0 = time.monotonic()
        try:
            r = self.c.post(self.url + "/api/chat", json={"model": self.model, "stream": False, "format": "json", "think": False, "keep_alive": "20m",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "options": {"temperature": 0, "seed": 7, "num_ctx": num_ctx, "num_predict": max_tokens}})
            if r.status_code == 400:      # model without a "think" switch
                body = json.loads(r.request.content); body.pop("think", None); r = self.c.post(self.url + "/api/chat", json=body)
            r.raise_for_status(); d = r.json()
            self.prompt_tokens += d.get("prompt_eval_count", 0); self.out_tokens += d.get("eval_count", 0)
            return parse_json(d["message"]["content"])
        except Exception as ex:
            self.errors += 1; print("  [llm error]", repr(ex)[:160], flush=True); return {}
        finally: self.calls += 1; self.llm_s += time.monotonic() - t0

def tokens(text: str) -> list[str]:
    t = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", t)
    for w in re.findall(r"[가-힣]{2,}", t): words += [w[i:i + 2] for i in range(len(w) - 1)]
    return words

class BM25:
    """Keyword retrieval over document chunks (Korean character bigrams, numbers, latin words). Deterministic, no model."""
    def __init__(self, chunks, k1: float = 1.4, b: float = 0.6):
        self.chunks = chunks; self.docs = [Counter(tokens(c.text)) for c in chunks]; self.k1, self.b = k1, b
        self.len = [sum(d.values()) for d in self.docs]; self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(t for d in self.docs for t in d); n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    def top(self, query: str, k: int):
        q = set(tokens(query)); sc = []
        for i, d in enumerate(self.docs):
            s = sum(self.idf.get(t, 0) * d[t] * (self.k1 + 1) / (d[t] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)) for t in q if t in d)
            sc.append((s, i))
        return [self.chunks[i] for s, i in sorted(sc, reverse=True)[:k] if s > 0]

def norm(t: str) -> str: return re.sub(r"[^0-9a-z가-힣]", "", (t or "").lower())

def overlap(a: str, b: str, n: int = 8) -> float:
    """Share of the shorter text's character n-grams found in the other."""
    a, b = norm(a), norm(b)
    if not a or not b: return 0.0
    if len(a) > len(b): a, b = b, a
    if len(a) <= n: return 1.0 if a in b else 0.0
    grams = {a[i:i + n] for i in range(len(a) - n + 1)}
    return sum(g in b for g in grams) / len(grams)

def snap_to_sentence(quote: str, sents: list[str]) -> str:
    """A model's quote is anchored to the real transcript sentence it came from; "" when it is not in the transcript."""
    best = max(sents, key=lambda s: overlap(quote, s, 6), default="")
    return best if best and overlap(quote, best, 6) >= 0.5 else ""

def dedup_and_rank(findings: list[Finding]) -> list[Finding]:
    """One question per problem: same sentence + similar question, or near-identical questions. Highest severity first."""
    live = [f for f in findings if not f.resolved and f.question.strip()]
    for f in live: f.score = f.score or SEVERITY.get(f.type, 1.0) + (0.3 if f.source else 0) + (0.2 if f.utterance else 0)
    out: list[Finding] = []
    for f in sorted(live, key=lambda x: -x.score):
        if any((f.utterance and f.utterance == o.utterance) or similarity(f.question, o.question) >= 0.6 for o in out): continue
        out.append(f)
    return out

def to_dicts(fs): return [asdict(f) for f in fs]
