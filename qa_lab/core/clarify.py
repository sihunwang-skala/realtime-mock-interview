"""Clarification requests from the answerer.

  * "다시 말씀해 주세요" / "못 들었어요" / "너무 빨라요"  -> kind "repeat": the current question is said again, unchanged.
  * "더 쉽게 말씀해 주세요" / "이해가 안 돼요"           -> kind "easier": NOT accommodated. The questioner keeps its stance:
    the same question is said again word for word (no simpler wording, no hint). The person answers as best they can and the
    answer quality is judged in the report.
Both are matched by rules (microseconds, no LLM call), so a turn never gets slower. These turns are not answers: they are flagged
`clarify` and never graded.
"""
from __future__ import annotations
import re
from .planner import is_repeat_request

EXTRA_REPEAT_RX = re.compile(r"(천천히|너무 ?빨라|한 ?번 ?만 ?더|다시 ?한 ?번)")
EASIER_RX = re.compile(r"(쉽게|쉬운 ?말|쉬운 ?표현|풀어서|간단(하게|히)|이해가 ?(안|잘 ?안|잘 ?못|못)|무슨 ?(말|뜻|소리)|뭔 ?(말|뜻|소리)|어려워)")
MAX_LEN = 60       # a clarification request is short; a long answer that merely contains such a word is a real answer
SHORT_LEN = 20     # up to this many characters, a keyword alone is taken as a request ("이해가 안 돼요")
# the presenter is about to answer, not asking: "간단히 말씀드리면 …", "쉽게 말해서 …", "한 번만 더 설명드리면 …"
ANSWERING_RX = re.compile(r"(말씀|설명|정리|요약)\s?(드리면|드리자면|드릴게|드리겠|드려)|말하(면|자면)|말해(서|보면)|설명하면|정리하면|요약하면|하자면|드리자면")
REQUEST_FORM_RX = re.compile(r"(주세요|주시겠|주실래|주시면|해 ?줘|부탁|\?|까요|인가요)")      # how a request to the evaluator ends

def classify(text: str) -> str | None:
    """'easier' | 'repeat' | None. 'easier' wins when both appear ("더 쉽게 다시 말씀해 주세요")."""
    t = (text or "").strip()
    if not t or len(t) >= MAX_LEN: return None
    if ANSWERING_RX.search(t): return None                                          # "간단히 말씀드리면 …" is the start of an answer
    if len(t) > SHORT_LEN and not REQUEST_FORM_RX.search(t): return None              # a longer sentence with no request form is an answer
    if EASIER_RX.search(t): return "easier"
    if is_repeat_request(t) or EXTRA_REPEAT_RX.search(t): return "repeat"
    return None
