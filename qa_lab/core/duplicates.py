"""Questions that would get the SAME ANSWER. Wording rules miss most of them, and meaning vectors could not tell them from different
questions in Korean (same meaning 0.17-0.69, "1st round" vs "2nd round" 0.87; measured 2026-12-01), so the question model judges.
Always in the background: while questions are being made, and while the person answers. Picking the next question is a set lookup."""
from __future__ import annotations
import re

CRITERION = """중복은 발표자가 '같은 대답'을 하게 되는 질문이다. 표현이 달라도 묻는 대상과 알고 싶은 것이 같으면 중복이다.
묻는 대상이 다르면(1기와 2기, 주강사와 보조강사, 서버 복구와 서버 용량, 방법과 시간처럼) 낱말이 비슷해도 중복이 아니다. 확실하지 않으면 중복이 아니다."""
POOL_SYS = f"""[질문 목록]에서 중복을 찾는다. {CRITERION}
JSON만: {{"same":[[번호,번호]]}}  (두 번호씩, 없으면 빈 목록)"""
ASKED_SYS = f"""[방금 한 질문]과 중복인 것을 [대기 질문]에서 찾는다. {CRITERION}
JSON만: {{"same":[번호]}}  (없으면 빈 목록)"""

def _figures(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))

def different_figures(a: str, b: str) -> bool:
    """Each names a figure the other does not: not treated as one question, whatever the model said."""
    x, y = _figures(a), _figures(b)
    return bool(x - y) and bool(y - x)

def numbered(questions: list[str]) -> str:
    return "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))

def pairs_from(d: dict, n: int) -> list[tuple[int, int]]:
    out = []
    for p in (d or {}).get("same") or []:
        try: a, b = int(p[0]) - 1, int(p[1]) - 1
        except (TypeError, ValueError, IndexError, KeyError): continue
        if a != b and 0 <= a < n and 0 <= b < n: out.append((a, b))
    return out

def picks_from(d: dict, n: int) -> list[int]:
    out = []
    for x in (d or {}).get("same") or []:
        try: i = int(x) - 1
        except (TypeError, ValueError): continue
        if 0 <= i < n: out.append(i)
    return out
