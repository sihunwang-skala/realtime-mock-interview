"""A short reaction to the answer, said before the next question ("네, 설명 잘 들었습니다."). Chosen by CODE from what is already known when
the button is pressed, so it adds no call and no wait. Never before an interruption or a challenge, never two turns in a row.
The phrases are plain data: an examiner persona can later bring its own."""
from __future__ import annotations
import random
from ..contracts import Action
from .bridges import Bridges

LONG_CHARS = 150        # a starting value: about 25 s of speech
GOOD_CHARS = 60         # "answered well" is not said about a few words
POOLS = {
    "good": ["네, 잘 설명해 주셨습니다.", "네, 답변 잘 들었습니다.", "네, 잘 이해했습니다."],        # judged as answering the question with a basis
    "long": ["네, 자세한 설명 잘 들었습니다.", "네, 설명 감사합니다.", "네, 말씀 잘 들었습니다."],   # long, quality not judged: thanks only, no praise
    "unknown": ["네, 알겠습니다.", "네, 괜찮습니다."],
}

def kind_for(answer: str, action: Action | None, dont_know: bool, judged: str, last_was_reaction: bool) -> str | None:
    if action in (Action.REPEAT, Action.CHALLENGE, Action.END): return None
    if dont_know: return "unknown"
    if last_was_reaction: return None                      # "now and then", not every time
    n = len(answer.strip())
    if judged == "충분" and n >= GOOD_CHARS: return "good"
    return "long" if n >= LONG_CHARS and judged != "아님" else None

class Reactions(Bridges):
    def __init__(self, rng: random.Random | None = None, pools: dict | None = None):
        super().__init__(rng); self.pools = pools or POOLS
    def peek(self, kind: str) -> str:
        if kind not in self._next: self._next[kind] = self.rng.choice([p for p in self.pools[kind] if p != self._last.get(kind)])
        return self._next[kind]
    def upcoming(self) -> list[str]: return [self.peek(k) for k in self.pools]
