"""A name or term that only SOUNDS different from the documents' word is the speech-to-text's mistake, not the speaker's.
No question is made about such a difference; where the misheard word merely appears in a question, the documents' spelling is used.
Figures are never touched. Compared letter by letter in Korean sounds (jamo), only for words of three syllables or more."""
from __future__ import annotations
import re

JOSA = re.compile(r"(으로부터|에서는|으로는|에게서|이라는|이라고|에서|으로|에게|까지|부터|보다|처럼|에는|라는|라고|은|는|이|가|을|를|와|과|로|에|의|도|만)$")
WORD = re.compile(r"[가-힣]{3,}")
ANY_WORD = re.compile(r"[가-힣]{2,}")
ASKS_THE_NAME = re.compile(r"무엇인가요|무엇입니까|무슨 ?(뜻|말|의미)|뭔가요|뭡니까|명칭|이름|지명|표기|철자|부르|어느 ?(것|쪽)[이을]? ?맞|같은 ?(곳|것|뜻|대상|의미)")

def jamo(word: str) -> list[tuple]:
    out = []
    for ch in word:
        n = ord(ch) - 0xAC00
        lead, vowel, tail = n // 588, n % 588 // 28, n % 28
        out.append(("c", lead)); out.append(("v", vowel))
        if tail: out.append(("t", tail))
    return out

def distance(a: list, b: list) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1): prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]

def stem(word: str) -> str:
    cut = JOSA.sub("", word)
    return cut if len(cut) >= 3 else word

def sounds_like(heard: str, written: str) -> bool:
    if heard == written or len(heard) < 3 or len(written) < 3 or heard[0] != written[0] or abs(len(heard) - len(written)) > 1: return False
    if heard.startswith(written) or written.startswith(heard): return False          # one word inside the other is another word, not a mishearing
    if heard[:min(len(heard), len(written)) - 1] == written[:min(len(heard), len(written)) - 1]: return False          # only the ENDING differs ("연결할/연결한"): grammar, not a mishearing
    a, b = jamo(heard), jamo(written)
    d = distance(a, b)
    return d <= 2 and d / max(len(a), len(b)) <= 0.25

class Vocabulary:
    """The documents' own words. A word counts as a term of theirs when it appears at least twice (names and subjects do)."""
    def __init__(self, documents: str):
        counts: dict[str, int] = {}; self.all: set[str] = set()
        for w in WORD.findall(documents or ""):
            self.all.add(w); s = stem(w); self.all.add(s); counts[s] = counts.get(s, 0) + 1
        self.terms = [w for w, n in counts.items() if n >= 2]
        self._by_first: dict[str, list[str]] = {}
        for t in self.terms: self._by_first.setdefault(t[0], []).append(t)

    def misheard(self, text: str) -> dict[str, str]:
        """{word as written in `text` (without its particle) -> the documents' term it sounds like}. Words the documents use are never listed."""
        out = {}
        for w in WORD.findall(text or ""):
            s = stem(w)
            if w in self.all or s in self.all: continue
            for heard in dict.fromkeys((s, w)):
                near = next((t for t in self._by_first.get(heard[0], []) if sounds_like(heard, t)), None)
                if near: out[heard] = near; break
        return out

    def clean_question(self, question: str, spoken: str = "") -> str:
        """-> the question with misheard words put right, or "" when the question is ABOUT the mishearing (it sets the heard word
        against the documents' word, and no figure is at stake). Only words that are in the TRANSCRIPT can be misheard: the
        wording a model chose for its question is never judged."""
        wrong = self.misheard(spoken)
        hits = {h: t for h, t in wrong.items() if h in question}
        if not hits: return question
        figures = len(set(re.findall(r"\d+(?:\.\d+)?", question.replace(",", ""))))
        if figures < 2:                                                   # no figure at stake: a question about the word itself goes
            for h, t in hits.items():
                others = [w for w in ANY_WORD.findall(question.replace(h, " "))]
                twin = any(w.startswith(t[:2]) or sounds_like(h, stem(w)) or stem(w) in wrong for w in others)          # set against the name, in any form ("...빛이")
                if twin or ASKS_THE_NAME.search(question): return ""
        for h, t in hits.items(): question = question.replace(h, t)
        return question
