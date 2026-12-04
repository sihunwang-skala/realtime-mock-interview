"""Weak spots of the delivery (from the presentation evaluation: the analysis engine's report.findings[]), turned into what an examiner would
really ask. Only what can be asked ALOUD is used: speech that slowed down, sped up, stopped, filled with fillers or faded. Looking away, body
sway and gestures cannot be asked about. A weak spot needs the sentence that was being said (`quote`): the question is about THAT point (one
basis, figure or method), never "explain the whole slide again", and it touches the delivery once, lightly, the way a person would."""
from __future__ import annotations
import json, re
from .interjection import _kw

SPEECH = {"FAST_SPEECH": "말씀이 빨라지셨", "SLOW_SPEECH": "말씀이 느려지셨", "MID_PAUSE": "말씀이 잠시 멈추셨", "LONG_SILENCE": "한참 말씀이 없으셨",
          "FILLER": "머뭇거리는 말이 잦으셨", "QUIET_VOICE": "목소리가 작아지셨", "TRAILING_DROP": "말끝이 작아지셨"}
MAX_ITEMS = 12

def parse_delivery(data) -> tuple[list[dict], int]:
    """-> (items, ignored). Accepts the whole report, {"findings": [...]}, or the list (also as a JSON string)."""
    if isinstance(data, str):
        try: data = json.loads(data)
        except Exception: return [], 0
    if isinstance(data, dict): data = data.get("findings") or (data.get("report") or {}).get("findings") or []
    items, ignored = [], 0
    for f in data if isinstance(data, list) else []:
        if not isinstance(f, dict): continue
        code, quote = str(f.get("code") or ""), " ".join(str(f.get("quote") or f.get("said") or "").split())
        if code not in SPEECH or f.get("type") not in (None, "improve") or len(quote) < 8: ignored += 1; continue          # a hold, a look or a posture, or nothing said to ask about
        try: start, end = float(f.get("start", 0)), float(f.get("end", f.get("start", 0)))
        except (TypeError, ValueError): start = end = 0.0
        items.append({"key": f"{code}|{f.get('slide')}|{round(start)}", "code": code, "label": SPEECH[code], "slide": f.get("slide"), "start": start, "end": end,
                      "quote": quote[:240], "value": f.get("value")})
    return items[:MAX_ITEMS], ignored + max(0, len(items) - MAX_ITEMS)

SYS = """당신은 제안 발표를 들은 평가위원이다. [미흡한 순간]은 발표 평가가 찾아낸, 발표자가 말하던 중 말이 흔들린 곳이다(말이 느려짐·빨라짐·멈춤·군말·목소리 작아짐). 순간마다 평가위원이 실제로 물을 법한 질문 하나를 쓴다.
규칙:
- 묻는 것은 그 순간에 말하던 핵심 내용 한 가지(근거, 수치, 방법, 기준)다. 장 전체나 발표 전체를 다시 설명하라고 하지 않는다.
- 질문 앞에서 그 순간을 자연스럽게 짚는다. 예: "운영 인력을 설명하실 때 말씀이 잠시 느려지셨는데, 그 인원은 어떤 기준으로 산정하셨나요?" 태도를 지적하거나 훈계하지 않고 한 번만 가볍게 말한다.
- [발화]를 그대로 옮기지 말고 핵심 낱말만 쓴다. 질문의 숫자와 용어는 [발화]·[제안서]·[RFP]에 있는 것만 쓴다. 자료에 없는 사실을 지어내지 않는다.
- 발화가 인사말이나 군더더기라 물을 내용이 없으면 use=false.
- question은 한국어 존댓말 한 문장, 70~110자, 한 가지만 묻는다. talk_quote는 [발화]에서 글자 그대로 옮긴 한 구절이다.
모든 번호를 빠짐없이 판정한다. JSON만: {"items":[{"n":1,"use":true,"question":"","talk_quote":""}]}"""

def prompt_rows(items: list[dict]) -> str:
    return "\n".join(f"{i + 1}. 장 {it['slide'] if it['slide'] is not None else '?'} · {int(it['start'])}~{int(it['end'])}초 · {it['label']}다 / 발화: {it['quote']}" for i, it in enumerate(items))

def usable(question: str, item: dict, known_figures: set[str]) -> str:
    """'' when the question may be asked; otherwise why not. Code decides, not the model."""
    from .planner import ko_ok
    from .prepared_answers import _figures
    q = " ".join(str(question or "").split())
    if not (10 <= len(q) <= 130) or not q.rstrip().endswith(("?", "？")): return "형식"
    if not ko_ok(q): return "문장이 온전하지 않음"
    if not _kw(q) & _kw(item["quote"]): return "그 순간의 내용을 묻지 않음"
    if _figures(q) - known_figures - _figures(item["quote"]): return "자료에 없는 숫자"
    return ""

def notes_for(items: list[dict], about: str, k: int = 2) -> list[dict]:
    """The weak spots that belong to what is being asked right now (shared words), at most k."""
    want = _kw(about)
    scored = sorted(((len(want & _kw(it["quote"])), i) for i, it in enumerate(items)), reverse=True)
    return [items[i] for n, i in scored[:k] if n >= 1]


def quote_at(by_start: dict, sec) -> str:
    """The sentence being said at second `sec`, from the timed pieces of a live recording ({start: (end, text)}): the sentence at the same
    relative position inside the piece that covers that second. '' when no piece covers it (an uploaded video has no timed pieces)."""
    from .importance import sentences
    try: sec = float(sec)
    except (TypeError, ValueError): return ""
    for start in sorted(by_start):
        end, text = by_start[start]
        if start <= sec <= end:
            sents = [x for x in sentences(text) if len(x) >= 8] or [text]
            i = min(len(sents) - 1, int((sec - start) / max(end - start, 1e-6) * len(sents)))
            return " ".join(sents[i].split())[:240]
    return ""

def fill_quotes(raw: list, by_start: dict) -> list:
    """Findings without a spoken sentence get it from the timed pieces (live recordings); the others are left as they are."""
    out = []
    for f in raw:
        if isinstance(f, dict) and f.get("code") in SPEECH and not (f.get("quote") or f.get("said")):
            q = quote_at(by_start, f.get("start"))
            f = {**f, "quote": q} if q else f
        out.append(f)
    return out


def ground_quote(quote: str, talk: str, floor: float = 0.6) -> str:
    """A quote must be in the talk as Q&A heard it. The engine hears the same talk through its own transcript, so the wording can differ a little
    (35% / 35퍼센트). Not found as written: the talk sentence that shares the most words with it (at least `floor` of the quote's words), else ''."""
    from .common_text import norm
    from .importance import sentences
    from .live_questions import grounded_in
    quote = " ".join(str(quote or "").replace("…", " ").split())
    if not quote or not talk: return ""
    if grounded_in(quote, norm(talk)): return quote
    want = _kw(quote)
    if not want: return ""
    best = max(((len(want & _kw(x)) / len(want), x) for x in sentences(talk) if len(x) >= 8), default=(0.0, ""))
    return " ".join(best[1].split())[:240] if best[0] >= floor else ""
