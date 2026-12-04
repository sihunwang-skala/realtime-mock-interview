"""Small text tools shared by live question generation and the benchmarks: keyword retrieval, speech chunking at speaking speed."""
from __future__ import annotations
import math, re
from collections import Counter
from dataclasses import dataclass

SPS = 4.82                        # Korean syllables per second INCLUDING pauses: Lee, Shin, Yoo & Kim (2017), 412 speakers, paragraph reading
MIN_S, MAX_S = 15.0, 30.0         # team code: SpeechChunks(minSec=15, maxSec=30, pause 0.7 s)

@dataclass
class Chunk:
    id: str
    text: str

def norm(t: str) -> str: return re.sub(r"[^0-9a-z가-힣]", "", (t or "").lower())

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

def speech_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", text) if len(s.strip()) > 3]

def syllables(s: str) -> int:
    return len(re.findall(r"[가-힣0-9]", s)) + len(re.findall(r"[A-Za-z]", s)) // 2

def chunk_schedule(transcript: str) -> list[dict]:
    """The talk cut the way the team's rehearsal page sends it (15 to 30 s), with the time each chunk ends at speaking speed."""
    t, cur, start, out = 0.0, [], 0.0, []
    for s in speech_sentences(transcript):
        d = syllables(s) / SPS
        if cur and t + d - start > MAX_S: out.append({"start": round(start, 1), "end": round(t, 1), "sentences": cur}); cur = []; start = t
        cur.append(s); t += d
        if t - start >= MIN_S: out.append({"start": round(start, 1), "end": round(t, 1), "sentences": cur}); cur = []; start = t
    if cur: out.append({"start": round(start, 1), "end": round(t, 1), "sentences": cur})
    return out

def related(open_q: list[dict], new: list[str], limit: int = 6) -> list[dict]:
    """Rule only (no model call): waiting questions that share 2+ key terms, or a number of 2+ digits, with the new speech."""
    from .importance import _kw
    k = set().union(*[_kw(s) for s in new]); nums = set(re.findall(r"\d[\d,.]+", " ".join(new))); scored = []
    for q in open_q:
        body = q["question"] + " " + q["utterance"]
        n = len(k & _kw(body)); m = len(nums & set(re.findall(r"\d[\d,.]+", body)))
        if n >= 2 or m: scored.append((n + 2 * m, q["id"], q))
    return [q for *_, q in sorted(scored, key=lambda x: (-x[0], x[1]))[:limit]]
