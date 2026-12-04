"""The short phrases said before a question: polite, varied, drawn at random, never the same one twice in a row.
The NEXT phrase of each kind is decided in advance (peek) and only changes after it has been spoken (used): the voice is made ahead of
time for "phrase + question", so drawing a new phrase at speaking time would throw that audio away and add seconds."""
from __future__ import annotations
import random

POOLS = {
    # cutting in while the person is still speaking
    "interject": ["말씀 중에 잠시만요.", "말씀 중에 죄송합니다.", "죄송하지만 잠깐 짚고 가겠습니다.", "잠시 말씀을 끊겠습니다.", "말씀 중에 실례하겠습니다.", "잠깐만 확인하고 이어가겠습니다."],
    # the first follow-up after an answer
    "followup": ["관련해서 질문드리겠습니다.", "답변에 이어서 질문드리겠습니다.", "말씀하신 내용과 관련해 여쭙겠습니다.", "그 부분을 조금 더 여쭙겠습니다.", "추가로 질문드리겠습니다.", "이 부분을 이어서 여쭙겠습니다."],
    # the second and third follow-up in a row
    "chain": ["이어서 질문드리겠습니다.", "한 가지만 더 여쭙겠습니다.", "같은 부분에서 하나 더 확인하겠습니다.", "그렇다면 이어서 여쭙겠습니다.", "조금만 더 들어가 보겠습니다."],
    # a conflict raised AFTER the answer has ended (nobody is being cut off, so no "잠시만요")
    "check": ["한 가지 확인하겠습니다.", "짚고 넘어갈 부분이 있습니다.", "확인차 여쭙겠습니다.", "먼저 확인이 필요한 부분이 있습니다."],
}

class Bridges:
    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random(); self._next: dict[str, str] = {}; self._last: dict[str, str] = {}

    def peek(self, kind: str) -> str:
        """The phrase the next `kind` will use. Stays the same until used()."""
        if kind not in self._next: self._next[kind] = self.rng.choice([p for p in POOLS[kind] if p != self._last.get(kind)])
        return self._next[kind]

    def used(self, phrase: str):
        """The phrase was spoken: draw a different one next time."""
        for kind, nxt in list(self._next.items()):
            if nxt == phrase: self._last[kind] = phrase; del self._next[kind]
