"""Questions made from the documents and the talk, ranked for the Q&A (moved here from the experiment so the app and the tests run the same code).
Proposal + talk = what is graded, RFP = the score sheet. Every question keeps its quote, rank, kind, RFP criterion and points.
Ranks: 1 wrong points, 2 what judges weigh, 3 numbers and basis, 4 the rest. The model names the kind; the CODE decides rank and order.
Calls go through an async caller `ask(system, user) -> dict`. No answer key and nothing written for one particular project is in any prompt."""
from __future__ import annotations
import asyncio, hashlib, json, pathlib, random, re, time
from .common_text import BM25, Chunk, norm, related
from .importance import split_materials, criteria, sentences as msentences
from .interjection import _kw
from .question_queue import similarity
from . import duplicates as DUP
from .misheard import Vocabulary
from ..contracts import Question, Action

TARGETS = {10: 20, 20: 40, 30: 60}
# kind -> asking rank. The model names the kind; the CODE decides the rank, so the order cannot drift with the model's mood.
KINDS = {"불일치": 1, "요건위반": 1, "발표보완": 2, "핵심주장": 2, "짧게넘어감": 2, "실현가능성": 2, "위험대응": 2, "차별성": 2, "새약속": 2, "수치근거": 3, "남은영역": 4}
MIN_PER_KIND = 4                              # questions wanted for a 10 / 20 / 30 minute Q&A

SYS = """당신은 제안 발표 뒤 질의응답을 준비하는 평가위원이다. [제안서]와 발표는 채점받는 내용이고 [RFP]는 채점 기준이다.
질문은 제안서나 발표에서 업체가 한 말에서 출발한다. RFP 문장 자체의 근거를 업체에게 묻지 않는다.
kind는 다음 중 하나를 그대로 쓴다:
- 불일치: RFP·제안서·발표 가운데 두 곳의 값이나 내용이 서로 다름
- 요건위반: 업체의 말이 RFP의 필수 요건(해야 함, 하지 말 것)을 어김
- 핵심주장: 제안이 목표를 이루는 핵심 방식. 무엇을 왜 이 방식으로 하는지, 그 방식으로 왜 목표가 달성되는지
- 짧게넘어감: 배점이 큰 평가 항목이나 제안서의 중요한 내용을 발표가 빠뜨렸거나 한 줄로 넘어감
- 실현가능성: 일정·인력·예산·기술이 서로 받쳐 주는지
- 위험대응: 요건을 겨우 맞추거나 못 맞출 위험, 실패했을 때의 대응
- 차별성: 다른 업체나 기존 방식과 무엇이 다른지
- 새약속: 제안서에 없는데 발표에서 새로 한 약속이 실제로 가능한지
- 수치근거: 제시한 수치와 예시의 계산, 출처, 전제
- 남은영역: 위에 해당하지 않고 아직 아무도 묻지 않은 부분
이름·지명·고유명사·용어가 소리만 비슷하게 다르게 적힌 것은 받아쓰기 오류이므로 틀린 점으로 보지 않고 그것을 묻지도 않는다. 틀린 점은 수치·기간·금액·인원·비율·대상·방식·약속처럼 뜻이 달라지는 것만이다. 발표자가 바로잡지 않으면 평가나 계약 내용이 달라지는 중요한 차이만 틀린 점으로 묻고, 표현·요약·순서의 차이나 영향이 없는 작은 차이는 묻지 않는다.
불일치와 요건위반은 확실할 때만 쓴다. 표현만 다르거나(숫자를 한글로 읽음, 받아쓰기 오타) 시점과 기간처럼 뜻이 다른 두 값은 틀린 것이 아니다.
발표자가 "아, 정정하겠습니다"처럼 스스로 고쳐 말하면 마지막 말만 본다. 고치기 전의 말은 문제 삼지 않는다.
좋은 질문: "있습니까?"처럼 예·아니오로 끝나는 것보다 왜, 어떻게, 그렇게 안 되면을 묻는다. 위험과 약점만 묻지 않고 효과와 강점을 설명할 기회가 되는 질문도 섞는다.
질문 규칙: 한국어 존댓말 한 문장, 한 가지만 묻는다. 소리로 들어도 알 수 있게 70자 안팎으로 쓴다. 틀린 점은 두 값이나 두 말을 함께 짚는다. 이미 있는 질문과 같은 것을 묻지 않는다. 자료에 없는 사실을 지어내지 않는다.
criterion은 [평가 항목]의 이름 중 하나를 그대로 쓴다. proposal_quote는 [제안서] 원문을, talk_quote는 발표 원문을 글자 그대로 옮긴다(둘 중 하나는 반드시 채운다).
JSON만: {"questions":[{"kind":"실현가능성","criterion":"","proposal_quote":"","talk_quote":"","question":""}],"updates":[]}"""
UPDATE = """[대기 질문]이 주어지면 새 발언이 각 질문을 어떻게 바꾸는지 "updates"에 넣는다(상관없는 것은 넣지 않는다).
status: keep=같은 말 반복. narrow=일부만 설명(남은 부분만 묻는 질문을 question에). resolved=그 질문이 묻는 것을 근거까지 설명했거나 스스로 정정함. conflict=정정한다는 말 없이 다른 값.
형식: {"id":1,"status":"","quote":"새 발언 원문 한 문장","question":""}"""

CORRECTION_SAID = re.compile(r"정정|죄송|잘못 ?말|바로 ?잡|다시 말씀드리면 .{0,10}아니라|아,? ?아니")

def may_close(question: dict, quote: str) -> bool:
    """Code, not the model, guards closing a question. Nothing closes on the very words that raised it; a wrong point closes
    only when the speaker openly corrects it (saying the right thing elsewhere leaves two different statements)."""
    raised = norm(question["talk_quote"])
    if raised and (norm(quote) in raised or raised in norm(quote)) and not CORRECTION_SAID.search(quote): return False
    return question["rank"] != 1 or bool(CORRECTION_SAID.search(quote))

def grounded_in(quote: str, doc: str) -> bool:
    """The quote is in the document. A PDF table can interleave a cell's wrapped lines, so a long quote also counts when
    nearly all of its 4-character pieces are there."""
    q = norm(quote)
    if len(q) < 6: return False
    if q in doc: return True
    grams = [q[i:i + 4] for i in range(len(q) - 3)]
    return len(q) >= 16 and sum(g in doc for g in grams) / len(grams) >= 0.85

def same_question(a: str, b: str) -> bool:
    ka, kb = _kw(a), _kw(b)
    return similarity(a, b) >= 0.6 or bool(ka and kb) and len(ka & kb) / len(ka | kb) >= 0.65

AUDIT_SYS = """이름·지명·고유명사·용어가 소리만 비슷하게 다르게 적힌 것은 받아쓰기 오류이므로 틀린 점으로 보지 않고 그것을 묻지도 않는다. 틀린 점은 수치·기간·금액·인원·비율·대상·방식·약속처럼 뜻이 달라지는 것만이다. 발표자가 바로잡지 않으면 평가나 계약 내용이 달라지는 중요한 차이만 틀린 점으로 묻고, 표현·요약·순서의 차이나 영향이 없는 작은 차이는 묻지 않는다.
당신은 제안 발표를 검수한다. [검수할 문장]을 번호 순서대로 하나씩, [제안서] 전체와 [RFP]에 대조해 판정한다. 모든 번호를 빠짐없이 판정한다.
- 불일치: 같은 항목인데 제안서와 값·횟수·시점·대상이 다르다 (예: 제안서는 매주인데 발표는 매달, 다음 날인데 며칠 뒤).
- 요건위반: RFP가 하라고 한 것을 안 하겠다거나, 하지 말라고 한 것을 하겠다고 한다.
- 새약속: 제안서 어디에도 없는 기능·무상 제공·보장·인력·기간을 하겠다고 약속한다.
- 정상: 제안서와 같거나 풀어서 말한 것, 인사·설명·요청, 판단할 수 없는 것.
숫자를 한글로 읽은 것과 말투 차이는 정상이다. "아, 정정하겠습니다"처럼 고쳐 말하면 고친 뒤의 말만 판정한다.
정상이 아닌 것에는 평가위원이 물을 질문을 한국어 존댓말 한 문장으로 쓴다. 두 값이나 두 말을 함께 짚는다.
JSON만: {"verdicts":[{"n":1,"kind":"정상|불일치|요건위반|새약속","proposal_quote":"대조한 제안서 원문(없으면 빈 칸)","criterion":"평가 항목 이름","question":""}]}"""
OMIT_SYS = """당신은 제안 발표를 검수한다. [제안서 항목]을 번호 순서대로 하나씩 [발표 전체]에서 찾는다. 모든 번호를 빠짐없이 판정한다.
- 없음: 발표에 그 내용이 전혀 없다. 한줄: 이름만 지나가고 내용·수치를 설명하지 않았다. 설명: 발표에서 내용을 말했다(다른 표현, 한글로 읽은 숫자 포함).
항목에 수치(건수·시간·기간·비율)가 있으면 그 수치나 같은 뜻의 말이 발표에 있어야 설명이다. 주제만 꺼내고 핵심 수치나 약속을 말하지 않았으면 한줄이다.
없음과 한줄에는 평가위원이 그 내용을 묻는 질문을 한국어 존댓말 한 문장으로 쓴다. "~하실 계획입니까?", "~하시나요?"처럼 예라고 답하면 끝나는 확인 질문은 쓰지 않는다. 그 수치·약속의 근거, 방법, 지키지 못할 위험 중 하나를 "어떻게/무엇을/왜"로 묻는다.
JSON만: {"verdicts":[{"n":1,"state":"없음|한줄|설명","criterion":"평가 항목 이름","question":""}]}"""

COMPLY_SYS = """이름·지명·고유명사·용어가 소리만 비슷하게 다르게 적힌 것은 받아쓰기 오류이므로 틀린 점으로 보지 않고 그것을 묻지도 않는다. 틀린 점은 수치·기간·금액·인원·비율·대상·방식·약속처럼 뜻이 달라지는 것만이다. 발표자가 바로잡지 않으면 평가나 계약 내용이 달라지는 중요한 차이만 틀린 점으로 묻고, 표현·요약·순서의 차이나 영향이 없는 작은 차이는 묻지 않는다.
당신은 제안서가 RFP를 지키는지 검수한다. [검수할 제안서 문장]을 번호 순서대로 하나씩 [RFP]와 대조한다. 모든 번호를 빠짐없이 판정한다.
- 요건위반: 제안서의 값이나 내용이 RFP가 정한 한도·최소·필수·금지에 어긋난다. 단가·비율·인원·차시·기간은 숫자를 직접 비교한다 (RFP가 "10만원 이내"인데 제안서가 12만원이면 위반).
- 불일치: 제안서 안의 숫자끼리 합계나 비율 계산이 맞지 않는다.
- 경계: 지키고는 있지만 RFP의 한도나 최소값과 똑같아 여유가 없다.
- 정상: 그 밖의 모든 것. 같은 항목인지 확실하지 않으면 정상이다 (다른 대상·다른 비목의 한도를 가져오지 않는다).
정상이 아니면 rfp_quote에 비교한 RFP 원문을 글자 그대로 옮기고(불일치는 빈 칸), 평가위원이 물을 질문을 한국어 존댓말 한 문장으로 쓴다. 두 값을 함께 짚는다.
JSON만: {"verdicts":[{"n":1,"kind":"정상|요건위반|불일치|경계","rfp_quote":"","criterion":"평가 항목 이름","question":""}]}"""

async def compliance(ask, view, rfp: str, proposal: str, crit) -> list[dict]:
    """Documents only, so it runs before the talk starts: every proposal sentence against the related RFP passages."""
    items = proposal_items(proposal); groups = [items[i:i + 8] for i in range(0, len(items), 8)]; flat = norm(rfp)
    ds = await asyncio.gather(*[ask(COMPLY_SYS, "[평가 항목]\n" + ", ".join(n for n, _ in crit) + f"\n\n[RFP]\n{view(chr(10).join(g), 3, 9000)}\n\n[제안서 전체]\n{proposal}\n\n[검수할 제안서 문장]\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(g))) for g in groups])
    found = []
    for g, d in zip(groups, ds):
        for v in (d.get("verdicts") or []):
            try: i = int(v.get("n"))
            except Exception: continue
            kind = v.get("kind"); quote = str(v.get("rfp_quote", ""))
            if not (1 <= i <= len(g)) or kind not in ("요건위반", "불일치", "경계"): continue
            if kind != "불일치" and not grounded_in(quote, flat): continue                  # no RFP words, no accusation
            found.append({"kind": "위험대응" if kind == "경계" else kind, "criterion": v.get("criterion", ""), "proposal_quote": g[i - 1], "talk_quote": "", "question": v.get("question", ""), "rfp_quote": quote})
    return found

VERIFY_SYS = """이름·지명·고유명사·용어가 소리만 비슷하게 다르게 적힌 것은 받아쓰기 오류이므로 틀린 점으로 보지 않고 그것을 묻지도 않는다. 틀린 점은 수치·기간·금액·인원·비율·대상·방식·약속처럼 뜻이 달라지는 것만이다. 발표자가 바로잡지 않으면 평가나 계약 내용이 달라지는 중요한 차이만 틀린 점으로 묻고, 표현·요약·순서의 차이나 영향이 없는 작은 차이는 묻지 않는다.
당신은 '틀린 점'이라고 표시된 질문을 발표자에게 묻기 전에 다시 확인한다. 각 번호마다 [RFP], [제안서], [발표 전체]를 직접 대조한다.
confirmed=true는 다음 중 하나가 원문에서 분명할 때뿐이다: 같은 항목의 값이 서로 다르다 / RFP의 한도·최소·금지·필수를 어긴다 / 제안서 안의 계산이 맞지 않는다.
confirmed=false: 더 설명을 요청할 뿐 어긋난 값이나 말이 없다 / 계획이 기준을 충족한다(최소 8인데 12, 한도 10인데 5) / 서로 다른 대상이나 항목을 비교했다 / 한 값이 다른 값의 일부라서 합쳐야 하는지 원문만으로 알 수 없다 / RFP에 그런 요구가 없다.
confirmed=false이면 soft_question에 틀렸다고 단정하지 않고 사실을 확인하는 존댓말 질문 한 문장을 쓴다.
JSON만: {"verdicts":[{"n":1,"confirmed":true,"why":"대조한 근거 한 구절","soft_question":""}]}"""

async def verify_wrong_points(ask, view, proposal: str, talk: str, questions: list[dict]) -> list[dict]:
    """One more look at everything about to be called wrong. -> [{"id", "confirmed", "why", "soft_question"}] (an unanswered item stays unconfirmed)."""
    out = []
    for k in range(0, len(questions), 8):
        g = questions[k:k + 8]
        about = "\n".join(q["question"] + " " + (q.get("rfp_quote") or "") + " " + q["proposal_quote"] + " " + q["talk_quote"] for q in g)
        d = await ask(VERIFY_SYS, f"[RFP]\n{view(about, 3, 10000)}\n\n[제안서]\n{proposal}\n\n[발표 전체]\n{talk}\n\n[확인할 질문]\n" +
                                    "\n".join(f"{i + 1}. {q['question']} (제안서: {q['proposal_quote']} / 발표: {q['talk_quote']} / RFP: {q.get('rfp_quote', '')})" for i, q in enumerate(g)))
        got = {}
        for v in (d.get("verdicts") or []):
            try: got[int(v.get("n"))] = v
            except Exception: pass
        for i, q in enumerate(g, 1):
            v = got.get(i, {})
            out.append({"id": q["id"], "answered": i in got, "confirmed": v.get("confirmed") is True, "why": str(v.get("why", ""))[:160], "soft_question": str(v.get("soft_question", ""))[:200]})
    return out


FORM_SYS = """당신은 평가위원이 소리 내어 읽을 질문 문장을 읽어 보고 문장이 온전한지만 확인한다. 질문의 내용이 맞는지는 보지 않는다.
온전하지 않은 문장: 서술어(동사)나 목적어가 빠져 뜻이 이어지지 않는다 / 명사만 이어 붙였다 / 조사가 어긋났다 / 말이 중간에 끊겼다 / 소리로 들으면 무엇을 묻는지 알 수 없다.
ok=true: 문장이 끝까지 읽히고 무엇을 묻는지 분명하다(조금 딱딱해도 괜찮다).
ok=false이면 fixed에 같은 것을 묻는 온전한 존댓말 한 문장(70자 안팎)을 쓴다. 원래 문장에 있는 낱말과 수치만 쓰고 새 사실을 더하지 않는다. 고칠 수 없으면 fixed를 빈 글자로 둔다.
JSON만: {"forms":[{"n":1,"ok":true,"fixed":""}]}"""

async def check_forms(ask, questions: list[dict]) -> list[dict]:
    """Does each question read as a whole sentence? -> [{"id", "answered", "ok", "fixed"}] (an unanswered one is left as it is)."""
    out = []
    for k in range(0, len(questions), 10):
        g = questions[k:k + 10]
        d = await ask(FORM_SYS, "[확인할 질문]\n" + "\n".join(f"{i + 1}. {q['question']}" for i, q in enumerate(g)))
        got = {}
        for v in (d.get("forms") or []) if isinstance(d, dict) else []:
            try: got[int(v.get("n"))] = v
            except Exception: pass
        for i, q in enumerate(g, 1):
            v = got.get(i, {})
            out.append({"id": q["id"], "answered": i in got, "ok": v.get("ok") is not False, "fixed": " ".join(str(v.get("fixed", "")).split())[:200]})
    return out

# ---------- first questions at once, when the whole talk arrives together (uploaded recording, script) ----------
QUICK_N = 3             # how many are made side by side
QUICK_CHARS = 300       # each from about this many characters of the talk, whole sentences only
QUICK_MIN = 150         # a shorter talk gets fewer pieces rather than thinner ones
READY_N = 3             # this many askable questions after the talk: the practice can start
SMALL_TALK = re.compile(r"안녕하|반갑습니다|감사합니다|발표를? ?(맡|시작)|목차|순서(로|입니다|대로)")
QUICK_SYS = """당신은 제안 발표를 들은 평가위원이다. [발표 일부]에 있는 말에서 출발해 발표자에게 물을 질문 하나를 만든다.
한국어 존댓말 한 문장, 한 가지만, 70자 안팎. [발표 일부]에 없는 사실을 지어내지 않고, 틀렸다고 단정하지 않는다.
quote는 질문의 근거가 된 [발표 일부]의 말을 글자 그대로 옮긴다. 물을 내용이 없으면(인사·목차) question을 빈 글자로 둔다.
JSON만: {"question":"","quote":""}"""

def quick_passages(talk: str, n: int = QUICK_N, chars: int = QUICK_CHARS) -> list[str]:
    """Up to n passages from different places in the talk (beginning, middle, end of the body). Greetings and the table of contents are left out."""
    sents = msentences(talk)
    if len("".join(sents)) < 0.7 * len(talk.strip()):                 # little or no punctuation: long runs are cut between words instead
        words = talk.split(); sents = []; run = ""
        for w in words:
            run = f"{run} {w}".strip()
            if len(run) >= 80: sents.append(run); run = ""
        if run: sents.append(run)
    body = [s for s in sents if not (len(s) < 80 and SMALL_TALK.search(s))]
    total = sum(len(s) + 1 for s in body)
    if total < 40: return []
    k = max(1, min(n, total // QUICK_MIN)); parts: list[list[str]] = [[] for _ in range(k)]; pos = 0
    for s in body:
        parts[min(k - 1, int((pos + len(s) / 2) * k / total))].append(s); pos += len(s) + 1
    out = []
    for part in parts:
        piece = ""
        for s in part:
            piece = f"{piece} {s}".strip()
            if len(piece) >= chars: break
        if piece: out.append(piece)
    return out

def proposal_items(text: str) -> list[str]:
    """The proposal's claims, ONE per sentence or table row: a wrapped prose line is joined to the next, table rows never are."""
    lines: list[str] = []
    for l in text.split("\n"):
        prev = lines[-1] if lines else ""
        row = lambda x: bool(re.search(r"\S\s{3,}\S", x.strip()))
        if prev and l.strip() and not row(prev) and not row(l) and len(prev) > 60 and not re.search(r"[.?!:]\s*$", prev) and not re.match(r"\s*(\d|[•·\-①②③④⑤(])", l): lines[-1] = prev + " " + l.strip()
        else: lines.append(l)
    return [x for s in lines for x in msentences(s) if len(x) >= 14]

def omission_rank(state: str, item: str, points: int, core: set[str]) -> tuple:
    """Which skipped items survive the cap: those holding a core number, then never said at all, then the heavier criterion."""
    nums = {n.replace(",", "") for n in re.findall(r"\d[\d,]*", item)}
    return (-len(nums & core), state != "없음", -points, not nums)

MAX_SKIPPED = 12      # skipped proposal items kept, most important first (8 cut real omissions off a 25-item proposal)
LONG_RFP = 8000      # a longer RFP is not sent whole: each call gets the passages related to what it is about

class RfpView:
    """The RFP as one call sees it. Short: all of it. Long: the opening summary plus the best-matching passages for the call's own sentences."""
    def __init__(self, rfp: str, limit: int = 6500):
        self.text = rfp; self.limit = limit
        if len(rfp) <= LONG_RFP: self.ix = None; return
        blocks, cur = [], ""
        for line in rfp.split("\n"):
            if cur and (len(cur) + len(line) > 700): blocks.append(cur); cur = ""
            cur += line.strip() + "\n"
        if cur.strip(): blocks.append(cur)
        self.blocks = [Chunk(f"RFP {i + 1}", b) for i, b in enumerate(blocks)]; self.ix = BM25(self.blocks)
    def __call__(self, about: str, per_sentence: int = 2, limit: int | None = None) -> str:
        if self.ix is None: return self.text
        qs = [q for q in msentences(about) if len(q) >= 12] or [about]
        step = max(1, len(qs) // 24); ranked = [self.ix.top(q, per_sentence) for q in qs[::step]]
        picked, size, seen = [], 0, set()
        for depth in range(per_sentence):
            for lst in ranked:
                if depth < len(lst) and lst[depth].id not in seen:
                    c = lst[depth]
                    if size + len(c.text) > (limit or self.limit): continue
                    seen.add(c.id); picked.append(c); size += len(c.text)
        return "\n".join(f"[{c.id}] {c.text}" for c in sorted(picked, key=lambda c: int(c.id.split()[1])))

PICK_N = 8            # BM25 candidates handed to the model
PICK_SYS = """[질문]에 답하거나 평가하는 데 가장 직접 필요한 RFP 대목을 [후보]에서 고른다. 관련이 큰 순서로 최대 {n}개 번호를 고른다. 관련 없는 대목은 고르지 않는다.
JSON만: {{"order":[3,1]}}"""

async def pick_view(view: "RfpView", ask, about: str, keep: int = 4) -> str:
    """The RFP passages for ONE question, for work that is never waited for (grading, a prepared answer): BM25 finds eight candidates, the model orders them
    by what the question needs (real RFPs, 45 talk-like sentences: the right passage first 71% -> 82-89%). Short RFP, no model, or any failure: the plain view."""
    if view.ix is None or ask is None: return view(about)
    try:
        cands = view.ix.top(about, PICK_N)
        if len(cands) < 2: return view(about)
        d = await ask(PICK_SYS.format(n=keep), f"[질문]\n{about}\n\n[후보]\n" + "\n\n".join(f"[{i + 1}] {c.text[:420]}" for i, c in enumerate(cands)))
        order = [int(n) - 1 for n in (d.get("order") or []) if str(n).isdigit() and 1 <= int(n) <= len(cands)] if isinstance(d, dict) else []
        chosen = [cands[i] for i in dict.fromkeys(order)][:keep]
        if not chosen: return view(about)
        return "\n".join(f"[{c.id}] {c.text}" for c in sorted(chosen, key=lambda c: int(c.id.split()[1])))
    except Exception: return view(about)

def big_numbers(text: str) -> set[str]:
    return {n for n in (x.replace(",", "") for x in re.findall(r"\d[\d,]*", text)) if len(n) >= 3}

def big_or_percent(text: str) -> set[str]:
    return big_numbers(text) | set(re.findall(r"\d+(?:\.\d+)?%", text))

def same_wrong_point(a: str, b: str) -> bool:
    """Two rank-1 questions resting on the same figures: two or more shared, and one question adds nothing of its own."""
    x, y = big_numbers(a), big_numbers(b)
    return len(x & y) >= 2 and (x <= y or y <= x)

def clean_kind(label) -> str:
    """The model sometimes writes "차별성 1개" or two kinds. An unreadable label gets the LAST rank, so it can never turn into an accusation."""
    t = str(label or "").replace(" ", "")
    if t in KINDS: return t
    found = [k for k, r in KINDS.items() if k in t and r > 1]
    return found[0] if len(found) >= 1 else "남은영역"

class Pool:
    def __init__(self, crit, rfp, proposal, talk):
        self.no_proposal = False                # no proposal came: "a new promise beyond the proposal" has nothing to compare with
        self.talk_has_gaps = False              # pieces of the recording are missing: "the talk skipped this" cannot be claimed
        self.per_quote = 2                      # rank 2-4 questions allowed on one proposal sentence; raised only when a short proposal runs out
        self.core_numbers: set[str] = set()      # numbers of the team's "messages that must get across": questions about them come early
        self.crit = crit; self.docs = {"제안서": norm(proposal), "발표": norm(talk), "RFP": norm(rfp)}; self.q: dict[int, dict] = {}; self.rejected: list[dict] = []; self.log: list[dict] = []
        self.vocab = Vocabulary(f"{rfp}\n{proposal}"); self.spoken = talk or ""          # the transcript as it was heard
    def add(self, d: dict, at: float, stage: str, spoken: str = "", owner: str = "") -> int:
        """owner: an evaluator agent's own questions. The limit of questions per proposal sentence is then counted among its own:
        another evaluator asking about the same sentence from another side is not a repeat (same wording and same meaning still are)."""
        n = 0
        for it in (d.get("questions") or []) if isinstance(d, dict) else []:
            if not isinstance(it, dict): continue
            if self.no_proposal and str(it.get("kind", "")) == "새약속": self.rejected.append({"why": "제안서가 없어 새 약속은 비교할 수 없음", "question": str(it.get("question", "")), "proposal_quote": "", "talk_quote": "", "stage": stage}); continue
            q = str(it.get("question", "")).strip(); pq = str(it.get("proposal_quote", "")).strip(); tq = str(it.get("talk_quote", "")).strip()
            kind = clean_kind(it.get("kind")); rank = KINDS[kind]
            said_q = q; q = self.vocab.clean_question(q, f"{self.spoken} {tq} {spoken}") if q else q
            if said_q and not q: self.rejected.append({"why": "발음이 비슷한 낱말 차이(받아쓰기 오류로 보임)", "question": said_q, "proposal_quote": pq, "talk_quote": tq, "stage": stage}); continue
            p_ok = grounded_in(pq, self.docs["제안서"]); t_ok = grounded_in(tq, self.docs["발표"])
            r_only = bool(it.get("material_id")) and grounded_in(str(it.get("rfp_quote", "")), self.docs["RFP"])      # e.g. a scored item the proposal never mentions
            why = ("전사에 빠진 구간이 있어 판단할 수 없음" if self.talk_has_gaps and kind == "짧게넘어감" and stage != "발표 전" else "형식" if len(q) < 10 or not rank else "근거 인용이 원문에 없음" if not (p_ok or t_ok or r_only)
                   else "중복" if any(same_question(q, x["question"]) and not DUP.different_figures(q, x["question"]) or rank == 1 and x["rank"] == 1 and (same_wrong_point(q, x["question"]) or
                                       kind == x["kind"] and p_ok and norm(pq) == norm(x["proposal_quote"]) and norm(tq if t_ok else "") == norm(x["talk_quote"])) for x in self.q.values() if not (rank == 1 and x.get("quick")))
                   else "같은 근거 반복" if rank > 1 and p_ok and sum(x["rank"] > 1 and norm(x["proposal_quote"]) == norm(pq) and (not owner or x.get("made_by") == owner) for x in self.q.values()) >= self.per_quote else "")
            if why: self.rejected.append({"why": why, "question": q, "proposal_quote": pq, "talk_quote": tq, "stage": stage}); continue
            c = str(it.get("criterion", "")).strip(); i = max(self.q, default=0) + 1
            nums = set(re.findall(r"\d[\d,]*", pq + " " + tq))
            self.q[i] = {"id": i, "rank": rank, "kind": kind, "rfp_quote": str(it.get("rfp_quote", ""))[:200], "core": bool({n.replace(",", "") for n in nums} & self.core_numbers), "criterion": c if c in dict(self.crit) else "", "points": dict(self.crit).get(c, 0),
                         "proposal_quote": pq if p_ok else "", "talk_quote": tq if t_ok else "", "question": q, "utterance": tq or pq, "status": "open", "ready_at": round(at, 1), "stage": stage, "material_id": str(it.get("material_id", "")), "material_key": str(it.get("material_key", ""))}; n += 1
            if owner: self.q[i].update(evaluator=owner, made_by=owner)
        return n
    def add_checked(self, items: list[dict], at: float, stage: str) -> int:
        """Findings of the sentence-by-sentence check. A wrong point replaces a milder question already made about the same words."""
        n = 0
        for it in items:
            if self.talk_has_gaps and it["kind"] == "짧게넘어감": continue
            tq = it.get("talk_quote", "")
            if it["kind"] in ("불일치", "요건위반", "새약속") and tq:
                old = [i for i, q in self.q.items() if q["talk_quote"] and norm(q["talk_quote"]) in norm(tq) or q["talk_quote"] and norm(tq) in norm(q["talk_quote"])]
                if any(self.q[i]["kind"] in ("불일치", "요건위반", it["kind"]) for i in old): continue
                for i in old: del self.q[i]
            elif it["kind"] == "짧게넘어감":                     # already asked in a milder form: keep that question, record that the talk skipped it
                pq = norm(it.get("proposal_quote", ""))
                same = [q for q in self.q.values() if q["rank"] in (2, 3, 4) and (same_question(it.get("question", ""), q["question"]) or q["proposal_quote"] and (norm(q["proposal_quote"]) in pq or pq in norm(q["proposal_quote"])))]
                if same:
                    best = max(same, key=lambda q: similarity(q["question"], it.get("question", "")))
                    if best["kind"] != "짧게넘어감": best.update(kind="짧게넘어감", rank=KINDS["짧게넘어감"], omitted_item=it.get("proposal_quote", "")); n += 1
                    continue
            elif it.get("material_id") and it["kind"] == "위험대응":            # the same risk about the same proposal sentence: keep ours, note the row
                pq = norm(it.get("proposal_quote", ""))
                same = [q for q in self.q.values() if q["kind"] == "위험대응" and pq and q["proposal_quote"] and (norm(q["proposal_quote"]) in pq or pq in norm(q["proposal_quote"]))
                        and big_or_percent(q["question"]) & big_or_percent(it.get("question", ""))]
                if same:
                    same[0]["material_id"] = same[0].get("material_id") or it["material_id"]; same[0]["material_key"] = same[0].get("material_key") or it.get("material_key", ""); continue
            n += self.add({"questions": [it]}, at, stage)
        return n
    def update(self, d: dict, shown: set[int], spoken: str, at: float):
        for u in (d.get("updates") or []) if isinstance(d, dict) else []:
            try: i = int(u.get("id"))
            except Exception: continue
            st = str(u.get("status", "")); quote = str(u.get("quote", ""))
            if i not in shown or st not in ("keep", "narrow", "resolved", "conflict"): continue
            ok = bool(norm(quote)) and norm(quote) in norm(spoken)
            self.log.append({"id": i, "status": st, "quote": quote, "grounded": ok, "at": round(at, 1), "before": self.q[i]["question"], "after": str(u.get("question", ""))})
            if ok and st in ("resolved", "narrow") and not may_close(self.q[i], quote):
                self.log[-1]["refused"] = True; continue
            if ok and st != "keep":
                better = self.vocab.clean_question(str(u.get("question", "")), quote)
                if st == "narrow" and len(better) >= 10: self.q[i]["question"] = better
                self.q[i]["status"] = st
    def live(self) -> list[dict]: return [q for q in self.q.values() if q["status"] != "resolved"]
    def listing(self) -> str: return "\n".join(f"- {q['question']}" for q in self.live()) or "없음"

# ---------- asking order (2026-12-01). A design choice informed by examination and questioning material; not itself tested by research. ----------
FIRST_WRONG = 3                                           # at most this many wrong points in the first batch
CYCLE = ("claim", "delivery", "claim", "number", "delivery", "number", "action", "edge")          # delivery weak spots twice a round: the presentation evaluation comes back in the questions          # claim -> figures and basis -> doing it / what sets it apart

def tier(q: dict) -> str:
    if q["rank"] == 1: return "wrong"
    if q["kind"] == "발표보완": return "delivery"                     # a weak spot of the delivery, asked as the examiner would
    if q["kind"] == "핵심주장": return "claim"
    if q["kind"] == "수치근거" or q.get("core"): return "number"          # the figures that must get across belong with the figures
    if q["kind"] in ("실현가능성", "위험대응"): return "action"
    if q["kind"] in ("차별성", "새약속"): return "edge"
    return "rest"                                          # skipped parts and other areas: when there is time

def draw_key(q: dict, seed) -> float:
    """Weighted random order inside one tier (Efraimidis-Spirakis): heavier RFP criteria and the key figures tend to come earlier.
    The same seed gives the same order, so a practice does not reshuffle while it runs."""
    u = (int.from_bytes(hashlib.sha256(f"{seed}:{q['id']}".encode()).digest()[:7], "big") + 1) / (2 ** 56 + 2)
    weight = (1 + (q.get("points") or 0) / 10) * (2 if q.get("core") else 1)
    return u ** (1 / weight)

def order(questions: list[dict], crit: list[tuple[str, int]], seed=0) -> list[dict]:
    """Asking order, by code. One core claim to settle in; then the wrong points that were confirmed (at most FIRST_WRONG, only if
    any); then claim, claim, figures, figures, doing/risk, differentiation/new promise, again and again. Wrong points beyond the first
    batch follow the first round; skipped parts and other areas come last. Inside a tier: weighted random. The same quote is not
    asked twice in a row when another can be."""
    quote = lambda q: q["proposal_quote"] or q["talk_quote"]
    wrong = sorted([q for q in questions if q["rank"] == 1], key=lambda q: (-q["points"], q["ready_at"]))
    pools = {t: sorted([q for q in questions if tier(q) == t], key=lambda q: -draw_key(q, seed)) for t in ("claim", "delivery", "number", "action", "edge", "rest")}
    out: list[dict] = []
    def take(name: str) -> bool:
        pool = pools[name]
        if not pool: return False
        last = quote(out[-1]) if out else None
        q = next((x for x in pool if quote(x) != last or not last), pool[0]); pool.remove(q); out.append(q); return True
    opened = any(take(t) for t in ("claim", "number", "action", "edge"))            # the opening: never a wrong point when anything else exists
    out += wrong[:FIRST_WRONG]; later = wrong[FIRST_WRONG:]
    turn = CYCLE[1:] if opened and not wrong and tier(out[0]) == "claim" else CYCLE       # nothing between: the opening counts as one of the two claims
    while any(pools[t] for t in set(CYCLE)):
        for t in turn: take(t)
        out += later; later = []; turn = CYCLE
    out += later
    while take("rest"): pass
    return out


# ---------- question materials from the analysis engine (report.qa_materials[]): candidates, never facts ----------
MATERIAL_KINDS = {"숫자 차이": "불일치", "산술": "불일치", "RFP와 다른 제안": "요건위반", "요건 경계": "위험대응", "빠뜨린 메시지": "짧게넘어감",
                  "제안서에 없는 약속": "새약속", "용어 바뀜": "남은영역", "위험한 곳": "위험대응"}

def parse_materials(data) -> list[dict]:
    """Accepts the whole analysis report, {"qa_materials": [...]}, or the list itself (also as a JSON string). Rows without a known type are skipped."""
    if isinstance(data, str):
        try: data = json.loads(data)
        except Exception: return []
    if isinstance(data, dict): data = data.get("qa_materials") or (data.get("report") or {}).get("qa_materials") or []
    out = []
    for r in data if isinstance(data, list) else []:
        if not isinstance(r, dict) or r.get("type") not in MATERIAL_KINDS: continue
        ev = [e for e in r.get("evidence_refs") or [] if isinstance(e, dict)]
        speech = r.get("speech_ref") or {}                  # null before the talk (document rows)
        pick = lambda *src: next((str(e.get("quote", "")) for e in ev if str(e.get("source", "")) in src), "")
        key = str(r.get("key") or "") or f"{r['type']}|{r.get('question', '')}"      # `key` survives the report; `id` and `rank` are renumbered there
        out.append({"key": key, "material_id": str(r.get("id", "")), "kind": MATERIAL_KINDS[r["type"]], "type": r["type"], "seed": str(r.get("question", "")),
                    "requirements": " ".join(str(x.get("text", "")) for x in r.get("requirement_refs") or [] if isinstance(x, dict)),
                    "proposal_quote": pick("제안서"), "rfp_quote": pick("RFP"), "talk_quote": str(speech.get("quote", "")) or pick("발화")})
    return out

POLISH_SYS = """이름·지명·고유명사·용어가 소리만 비슷하게 다르게 적힌 것은 받아쓰기 오류다. 그런 차이를 말하는 재료는 use=false다.
당신은 평가위원이다. [재료]는 다른 분석기가 찾은 질문 후보라 틀릴 수 있다. 각 번호를 [RFP], [제안서], [발표 전체]에서 직접 확인한다.
종류마다 성립 조건이 다르다.
- 요건 경계: 제안 값이 RFP의 한도·최소와 "같아서 여유가 없는 것" 자체가 질문거리다. 값이 같거나 기준을 지킨다는 이유로 버리지 않는다. 같은 대상을 비교했으면 use=true이고, 지키지 못할 위험과 대비를 묻는다.
- 숫자 차이·산술·RFP와 다른 제안: 같은 대상의 값이 실제로 다르거나 계산·기준에 어긋날 때만 use=true.
- 빠뜨린 메시지: 발표 전체에서 그 내용을 설명하지 않았을 때 use=true.
- 제안서에 없는 약속·용어 바뀜·위험한 곳: 원문에서 확인되면 use=true.
use=false: 원문을 보면 위 조건이 성립하지 않는다 (서로 다른 대상의 숫자를 비교함, 같은 뜻을 다르게 말함, 근거 문장이 원문에 없음).
모든 번호를 빠짐없이 판정한다.
use=true이면 question에 평가위원이 소리 내어 묻는 한국어 존댓말 한 문장을 쓴다. 70자 안팎, 한 가지만 묻는다. 자료에 없는 사실을 지어내지 않는다.
criterion은 [평가 항목]의 이름 중 하나를 그대로 쓴다. proposal_quote에는 근거가 되는 [제안서] 원문을 글자 그대로 옮긴다(없으면 빈 칸). why는 판단 근거 한 구절.
JSON만: {"verdicts":[{"n":1,"use":true,"why":"","criterion":"","proposal_quote":"","question":""}]}"""

class LiveQuestions:
    """One presentation. prepare() before the talk, feed() for each 15 to 30 s of speech, finish() when the talk ends. All calls run beside the
    Q&A, never inside an answer turn. `ordered()` is always usable: it returns what is ready so far."""
    def __init__(self, rfp: str, proposal: str, gen, check, crit=None, core_text: str = "", materials=None, on_change=None, log=None):
        self.rfp, self.proposal, self.gen, self.check = rfp or "", proposal, gen, check
        self.proposal_missing = not (proposal or "").strip()          # no proposal came: the talk stands in for it once it is over (no talk-vs-proposal questions)
        self.crit = crit if crit is not None else (criteria(split_materials(f"[RFP: r]\n{rfp}")) if rfp else [])
        self.pool = Pool(self.crit, self.rfp, proposal, ""); self.view = RfpView(self.rfp); self.rows: list[dict] = []; self.errors: list[str] = []
        self.pool.core_numbers = {n.replace(",", "") for n in re.findall(r"\d[\d,]*", core_text) if len(n) >= 2}
        self.materials = parse_materials(materials); self.material_log: list[dict] = []; self.material_state: dict = {}
        self.delivery: list[dict] = []; self.delivery_seen: set = set()          # weak spots of the delivery (presentation evaluation): asked, and mentioned in follow-ups
        self.on_change = on_change; self.log = log or (lambda m: None); self.said: list[str] = []; self.talk = ""
        self.stage = "대기"; self.done = False; self.t0 = time.monotonic(); self.lock = asyncio.Lock()

    def at(self) -> float: return time.monotonic() - self.t0
    def ordered(self) -> list[dict]: return order(self.pool.live(), self.crit)
    def askable(self, seed=0) -> list[dict]:
        """What may be asked right now: nothing is called wrong before it has had its second look."""
        ready = {q["id"]: q for q in self.pool.live() if q["rank"] != 1 or q.get("verified")}
        better = lambda q: (q["rank"], q["id"])
        rows = order([q for q in ready.values() if not any(i in ready and better(ready[i]) < better(q) for i in q.get("same_as", ()))], self.crit, seed)      # of two that mean the same, one
        if not getattr(self, "panel", False): return rows
        from .panel import order_turns
        return order_turns(rows)

    # ---------- the same question in other words ----------
    def mark_same(self, a: dict, b: dict) -> bool:
        if DUP.different_figures(a["question"], b["question"]): return False
        a["same_as"] = sorted({*a.get("same_as", ()), b["id"]}); b["same_as"] = sorted({*b.get("same_as", ()), a["id"]}); return True

    async def dedupe(self):
        """Judge the waiting questions together. Not under the talk lock: nothing waits for it. One run at a time; new ones are picked up by the next."""
        if getattr(self, "deduping", False): return
        self.deduping = True
        try:
            while True:
                items = list(self.pool.live()); ids = {q["id"] for q in items}
                if len(items) < 2 or ids <= self.__dict__.get("judged", set()): break
                t = time.monotonic(); d = await self._safe(self.check, DUP.POOL_SYS, "[질문 목록]\n" + DUP.numbered([q["question"] for q in items]))
                if "same" not in d: break                                   # no answer: tried again at the next change
                found = sum(self.mark_same(items[a], items[b]) for a, b in DUP.pairs_from(d, len(items)))
                self.judged = ids; self._changed({"stage": "중복 질문 정리", "call_s": round(time.monotonic() - t, 2), "added": 0, "checked": len(items), "same_pairs": found})
        finally: self.deduping = False

    async def same_as_asked(self, asked: str) -> set[int]:
        """A question made on the spot (a follow-up) was asked: which waiting ones would get the same answer?"""
        items = [q for q in self.pool.live() if q["question"] != asked]
        if not items: return set()
        d = await self._safe(self.check, DUP.ASKED_SYS, f"[방금 한 질문]\n{asked}\n\n[대기 질문]\n" + DUP.numbered([q["question"] for q in items]))
        return {items[i]["id"] for i in DUP.picks_from(d, len(items)) if not DUP.different_figures(asked, items[i]["question"])}
    def status(self) -> dict:
        live = self.pool.live()
        return {"stage": self.stage, "done": self.done, "n": len(live), "by_rank": {r: sum(q["rank"] == r for q in live) for r in (1, 2, 3, 4)}, "errors": self.errors[-3:]}
    def _changed(self, row: dict):
        row.setdefault("total", len(self.pool.live())); self.rows.append(row); self.log(f"{row['stage']} {row.get('call_s', '')}s +{row.get('added', 0)} total {row['total']}")
        if self.on_change: self.on_change()

    async def _safe(self, ask, system: str, user: str) -> dict:
        """One failed call loses one step, never the whole set. The failure is kept so it is not read as 'no problem found'."""
        try:
            d = await ask(system, user); return d if isinstance(d, dict) else {}
        except Exception as ex:
            if type(ex).__name__ == "BudgetExceeded": raise
            self.errors.append(f"{self.stage}: {type(ex).__name__}: {str(ex)[:160]}"); return {}
    def _checker(self):
        return lambda s, u: self._safe(self.check, s, u)
    def _head(self, about: str) -> str:
        crit = "\n".join(f"- {n} ({p}점)" for n, p in self.crit) or "없음"
        return f"[평가 항목]\n{crit}\n\n[RFP]\n{self.view(about) if self.rfp else '없음 (RFP와는 대조하지 않는다)'}\n\n[제안서]\n{self.proposal}"
    async def _make(self, user: str, extra: str = "") -> tuple[dict, float]:
        t = time.monotonic(); d = await self._safe(self.gen, SYS + ("\n" + extra if extra else ""), user); return d, time.monotonic() - t

    async def prepare(self):
        """Documents only, before the talk: first questions, and the proposal checked against the RFP."""
        async with self.lock:
            if self.proposal_missing: self.stage = "발표 대기"; return          # nothing to read before the talk
            self.stage = "발표 전 준비"; quota = ", ".join(f"{c} {max(1, round(12 * p / (sum(x for _, x in self.crit) or 1)))}개" for c, p in self.crit)
            async def first():
                d, secs = await self._make(self._head(self.proposal) + "\n\n[이번에 할 일]\n발표 전이다. 제안서를 읽고 질문 12개를 만든다." + (f" 평가 항목별 개수: {quota}." if quota else "") + " kind는 핵심주장, 실현가능성, 위험대응, 차별성, 수치근거 위주로 쓴다. 핵심주장은 3개 이상 쓴다. 문서끼리 확실히 틀린 점이 있으면 불일치나 요건위반도 쓴다.")
                self._changed({"stage": "발표 전(자료만)", "call_s": round(secs, 2), "added": self.pool.add(d, self.at(), "발표 전")})
            async def documents():
                if not self.rfp: return
                t = time.monotonic(); found = await compliance(self._checker(), self.view, self.rfp, self.proposal, self.crit)
                self._changed({"stage": "제안서-RFP 대조(발표 전)", "call_s": round(time.monotonic() - t, 2), "added": self.pool.add_checked(found, self.at(), "제안서-RFP 대조")})
            await asyncio.gather(first(), documents()); self.stage = "발표 대기"
        self._dedupe_later(); self._agents_later()

    def _agents_later(self):
        """The six evaluator agents, after the first questions exist: nothing the practice waits for."""
        if not getattr(self, "panel", False) or self.__dict__.get("agents_task") is not None: return
        from .panel import all_agents
        async def run():
            await all_agents(self); await self.dedupe()
        self.agents_task = asyncio.ensure_future(run())

    def _hear(self, text: str):
        self.talk = (self.talk + " " + text).strip(); self.pool.docs["발표"] = norm(self.talk); self.pool.spoken = self.talk

    def _dedupe_later(self):
        task = asyncio.ensure_future(self.dedupe()); self.__dict__.setdefault("dedupe_tasks", []).append(task)

    async def _dedupe_done(self):
        await asyncio.gather(*self.__dict__.get("dedupe_tasks", []), return_exceptions=True)
        await self.dedupe(); self.dedupe_tasks = []

    async def feed(self, sentences_: list[str] | str, label: str = ""):
        """One chunk of the talk: new questions, and the waiting ones re-checked against what was just said."""
        sents = msentences(sentences_) if isinstance(sentences_, str) else list(sentences_)
        if not sents: return
        async with self.lock:
            self.stage = "발표 듣는 중"; new = " ".join(sents); self._hear(new); k = len(self.said) + 1
            waiting = related(self.pool.live(), sents, limit=8)
            user = self._head(new) + f"\n\n[지금까지의 발표]\n{' '.join(self.said)[-1500:] or '없음'}\n\n[이번 발언]\n{new}\n\n[이미 있는 질문]\n{self.pool.listing()}"
            if waiting: user += "\n\n[대기 질문]\n" + "\n".join(f"{q['id']}. {q['question']}" for q in waiting)
            user += "\n\n[이번에 할 일]\n이번 발언에서 새로 물을 수 있는 질문을 0~3개 만든다. 발표는 아직 진행 중이므로 '발표에서 빠졌다'는 질문은 만들지 않는다."
            d, secs = await self._make(user, UPDATE); at = self.at()
            self.pool.update(d, {q["id"] for q in waiting}, new, at); n = self.pool.add(d, at, label or f"발언 {k}", new); self.said.append(new)
            self._attach_all()                                    # analysis rows may be ahead of the talk text still queued here
            self._changed({"stage": label or f"발언 {k}", "call_s": round(secs, 2), "added": n, "checked": len(waiting)})
        if n: self._dedupe_later()

    async def quick(self, talk: str):
        """A few questions from short pieces of the talk, side by side and NOT under the talk lock: each can be asked as soon as it
        arrives. They are not checked against the documents, so they rank last and give way to the ranked ones."""
        pieces = quick_passages(talk)
        if not pieces: return
        if not self.pool.docs["발표"]: self.pool.docs["발표"] = norm(talk)          # their quotes are checked against the talk
        t = time.monotonic()
        async def one(piece):
            d = await self._safe(self.gen, QUICK_SYS, "[발표 일부]\n" + piece)
            before = max(self.pool.q, default=0)
            added = self.pool.add({"questions": [{"kind": "남은영역", "talk_quote": d.get("quote", ""), "question": d.get("question", "")}]}, self.at(), "빠른 질문")
            if added: self.pool.q[before + 1]["quick"] = True
            self._changed({"stage": "빠른 질문", "call_s": round(time.monotonic() - t, 2), "added": added})
        await asyncio.gather(*[one(p) for p in pieces])

    async def add_delivery(self, data) -> int:
        """The presentation evaluation's weak spots (speech that slowed, sped up, stopped, filled, faded) become questions about THAT point.
        The model writes the sentence; code decides whether it may be asked. -> how many questions were added."""
        from .delivery import parse_delivery, SYS as DSYS, prompt_rows, usable
        from .prepared_answers import _figures
        from .delivery import ground_quote
        items, _ = parse_delivery(data)
        items = [i for i in items if i["key"] not in self.delivery_seen]
        for i in items: i["quote"] = ground_quote(i["quote"], self.talk)          # the engine's wording may differ a little from what was heard here
        items = [i for i in items if i["quote"]]
        if not items: return 0
        for i in items: self.delivery_seen.add(i["key"])
        self.delivery += items; t = time.monotonic()
        about = " ".join(i["quote"] for i in items); known = _figures(f"{self.rfp} {self.proposal} {self.talk}")
        d = await self._safe(self.check, DSYS, f"[RFP]\n{self.view(about, 3, 9000) if self.rfp else '없음'}\n\n[제안서]\n{self.proposal}\n\n[발표 전체]\n{self.talk}\n\n[미흡한 순간]\n{prompt_rows(items)}")
        rows, src_of = [], {}
        for v in d.get("items") if isinstance(d.get("items"), list) else []:
            try: it = items[int(v["n"]) - 1]
            except Exception: continue
            if v.get("use") is not True: continue
            q = " ".join(str(v.get("question", "")).split()); why = usable(q, it, known)
            if why: self.pool.rejected.append({"why": "발표 미흡 연결: " + why, "question": q, "proposal_quote": "", "talk_quote": it["quote"], "stage": "발표 미흡 연결"}); continue
            tq = str(v.get("talk_quote") or it["quote"]); tq = tq if grounded_in(tq, self.pool.docs["발표"]) else it["quote"]
            rows.append({"kind": "발표보완", "question": q, "talk_quote": tq, "proposal_quote": "", "criterion": ""}); src_of[len(rows) - 1] = it
        before = set(self.pool.q); n = self.pool.add({"questions": rows}, self.at(), "발표 미흡 연결")
        from .question_queue import similarity
        for i in set(self.pool.q) - before:                       # which weak spot made this question: by the sentence it was written from, never by the quote (neighbouring windows share one)
            r = self.pool.q[i]; k = max(range(len(rows)), key=lambda j: similarity(r["question"], rows[j]["question"]), default=None)
            if k is not None and similarity(r["question"], rows[k]["question"]) >= 0.8:
                r["delivery"] = {x: src_of[k][x] for x in ("code", "label", "slide", "start", "end")}
        if getattr(self, "panel", False):
            from .panel import supervise
            await supervise(self)
        self._changed({"stage": "발표 미흡 연결", "call_s": round(time.monotonic() - t, 2), "added": n}); return n
    async def add_materials(self, data=None):
        """The analysis engine's rows are candidates: each is read against the originals, rewritten as an examiner would ask it, and
        anything it would call wrong is checked once more before it is asked that way."""
        rows = parse_materials(data) if data is not None else self.materials
        if not rows: return
        # NOT under the talk lock: the rows arrive about 1 s after the talk ends and must not wait for the sentence check and top-ups
        await self._add_materials(rows); await self._confirm("재료의 틀린 점 재확인")
    async def _add_materials(self, rows: list[dict]):
        fresh = []
        for r in rows:                                          # one row per key: before the talk, then again (with the speech) in the report
            st = self.material_state.get(r["key"])
            if st is None:
                self.material_state[r["key"]] = {"used": None, "talk_quote": r["talk_quote"]}; fresh.append(r)
            elif r["talk_quote"] and not st["talk_quote"]:
                st["talk_quote"] = r["talk_quote"]
                if st["used"] is False: st["used"] = None; fresh.append(r)       # turned down on the documents alone: read once more with what was said
                else: self._attach_speech(r["key"])                              # already a question (asked or waiting): only what was said is added
        rows = fresh
        if not rows: return
        t = time.monotonic(); groups = [rows[i:i + 8] for i in range(0, len(rows), 8)]
        def ask_about(g):
            about = " ".join(r["seed"] + " " + r["proposal_quote"] + " " + r["rfp_quote"] + " " + r["talk_quote"] for r in g)
            return self._safe(self.check, POLISH_SYS, "[평가 항목]\n" + ", ".join(n for n, _ in self.crit) + f"\n\n[RFP]\n{self.view(about, 3, 9000) if self.rfp else '없음'}\n\n[제안서]\n{self.proposal}\n\n[발표 전체]\n{self.talk or '아직 없음'}\n\n[재료]\n" +
                              "\n".join(f"{i + 1}. 종류: {r['type']} / 후보 질문: {r['seed']} / 제안서: {r['proposal_quote']} / RFP: {r['rfp_quote']} / 발화: {r['talk_quote']} / 평가 항목: {r['requirements'][:120]}" for i, r in enumerate(g)))
        def numbered(g, d):
            got = {}
            for v in d.get("verdicts") or []:
                try: got[int(v.get("n"))] = v
                except Exception: pass
            return [(r, got.get(i)) for i, r in enumerate(g, 1)]
        pairs = [x for g, d in zip(groups, await asyncio.gather(*[ask_about(g) for g in groups])) for x in numbered(g, d)]
        missed = [r for r, v in pairs if v is None]
        if missed: pairs = [x for x in pairs if x[1] is not None] + numbered(missed, await ask_about(missed))
        items = []
        for r, v in pairs:
                answered = v is not None; v = v or {}; use = v.get("use") is True
                self.material_state[r["key"]]["used"] = use if answered else None
                if not answered: self.material_state.pop(r["key"])                # no answer: a later delivery may try again
                self.material_log.append({"material_id": r["material_id"], "type": r["type"], "used": use, "why": str(v.get("why", ""))[:160] if answered else "확인 응답을 받지 못함"})
                if use: items.append({"kind": r["kind"], "criterion": v.get("criterion", ""), "proposal_quote": v.get("proposal_quote") or r["proposal_quote"], "talk_quote": r["talk_quote"],
                                      "rfp_quote": r["rfp_quote"], "question": v.get("question", ""), "material_id": r["material_id"], "material_key": r["key"]})
        n = self.pool.add_checked(items, self.at(), "분석 엔진 재료")
        for it in items: self._attach_speech(it["material_key"])               # the report may have arrived while the document row was being read
        self._changed({"stage": "분석 엔진 재료", "call_s": round(time.monotonic() - t, 2), "added": n, "received": len(rows), "passed_check": len(items)})

    def _attach_all(self):
        for key in list(self.material_state): self._attach_speech(key)

    def _attach_speech(self, key: str):
        said = (self.material_state.get(key) or {}).get("talk_quote", "")
        if not said or not grounded_in(said, self.pool.docs["발표"]): return
        for q in self.pool.q.values():
            if q.get("material_key") == key and not q["talk_quote"]: q["talk_quote"] = said

    async def _audit(self):
        """Every sentence of the talk, a few at a time, by the checker; then every proposal item the talk skipped."""
        t = time.monotonic(); talk = self.talk; proposal = self.proposal; crit = self.crit
        def as_int(v):
            try: return int(v)
            except Exception: return 0
        sents = msentences(talk); groups = [sents[i:i + 8] for i in range(0, len(sents), 8)]
        base = lambda g: "[평가 항목]\n" + ", ".join(n for n, _ in crit) + f"\n\n[RFP]\n{self.view(' '.join(g), 3, 9000) if self.rfp else '없음 (RFP와는 대조하지 않는다)'}\n\n[제안서]\n{proposal}"
        items = proposal_items(proposal)
        *ds, d = await asyncio.gather(*[self._safe(self.check, AUDIT_SYS, base(g) + "\n\n[검수할 문장]\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(g))) for g in groups],
                                      self._safe(self.check, OMIT_SYS, "[평가 항목]\n" + ", ".join(n for n, _ in crit) + "\n\n[발표 전체]\n" + talk + "\n\n[제안서 항목]\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(items))))
        found = []
        for g, one in zip(groups, ds):
            for v in one.get("verdicts") or []:
                i = as_int(v.get("n"))
                if 1 <= i <= len(g) and v.get("kind") in ("불일치", "요건위반", "새약속"):
                    found.append({"kind": v["kind"], "criterion": v.get("criterion", ""), "proposal_quote": v.get("proposal_quote", ""), "talk_quote": g[i - 1], "question": v.get("question", "")})
        skipped = sorted([v for v in d.get("verdicts") or [] if v.get("state") in ("없음", "한줄") and 1 <= as_int(v.get("n")) <= len(items)],
                         key=lambda v: omission_rank(v["state"], items[as_int(v["n"]) - 1], dict(crit).get(v.get("criterion", ""), 0), self.pool.core_numbers))[:MAX_SKIPPED]
        found += [{"kind": "짧게넘어감", "criterion": v.get("criterion", ""), "proposal_quote": items[as_int(v["n"]) - 1], "talk_quote": "", "question": v.get("question", "")} for v in skipped]
        self._changed({"stage": "문장별 검수", "call_s": round(time.monotonic() - t, 2), "added": self.pool.add_checked(found, self.at(), "문장별 검수"), "sentences": len(sents), "proposal_items": len(items)})

    async def _read_check(self, stage: str):
        """Every question is read once as a sentence: one with a missing verb or object is made whole (same point, same words), or not asked at all."""
        todo = [q for q in self.pool.live() if not q.get("form_checked") and not q.get("quick")]
        if not todo: return
        t = time.monotonic(); fixed = dropped = 0
        for v in await check_forms(self._checker(), todo):
            q = self.pool.q.get(v["id"])
            if q is None or not v["answered"]: continue            # no answer is not a "no": looked at again next time
            q["form_checked"] = True
            if v["ok"]: continue
            if len(v["fixed"]) >= 10: q.update(question=v["fixed"], reworded_from=q["question"]); fixed += 1
            else: q.update(status="resolved", dropped="문장이 온전하지 않음"); dropped += 1
        self._changed({"stage": stage + " · 문장 확인", "call_s": round(time.monotonic() - t, 2), "added": 0, "checked": len(todo), "fixed": fixed, "dropped": dropped})

    async def _confirm(self, stage: str):
        """Before anything is called wrong: one more look. What it does not confirm is NOT asked at all (2026-12-01: only wrong points that
        matter are asked; a softened version of an unconfirmed one was still a question about nothing)."""
        await self._read_check(stage)
        todo = [q for q in self.pool.live() if q["rank"] == 1 and not q.get("verified") and not q.get("verifying")]
        if not todo: return
        t = time.monotonic(); down = 0
        for q in todo: q["verifying"] = True
        for v in await verify_wrong_points(self._checker(), self.view, self.proposal, self.talk or "아직 없음", todo):
            q = self.pool.q.get(v["id"])
            if q is None: continue                                # replaced meanwhile by a sharper finding about the same words
            q.pop("verifying", None)
            if not v["answered"]: continue                        # no answer is not a "no": it stays unasked and is looked at again next time
            q["verified"] = True; q["verify_why"] = v["why"]
            if not v["confirmed"]:
                q.update(status="resolved", accused=q["question"], dropped="재확인에서 틀린 점이 아니라고 판단"); down += 1
        self._changed({"stage": stage, "call_s": round(time.monotonic() - t, 2), "added": 0, "checked": len(todo), "downgraded": down})

    async def _topup(self, target: int, rounds: int = 8):
        """Fill up to the target, and every kind that can honestly be asked up to MIN_PER_KIND. Wrong points and new promises are found, never filled in."""
        fillable = [k for k, r in KINDS.items() if r > 1 and k not in ("새약속", "발표보완")]; talk = self.talk or "아직 발표 전이다."; empty = 0
        for r in range(1, rounds + 1):
            self.stage = "질문 보충"
            lack = {k: MIN_PER_KIND - sum(q["kind"] == k for q in self.pool.live()) for k in fillable}; lack = {k: v for k, v in lack.items() if v > 0}
            need = target - len(self.pool.live())
            if need <= 0 and not lack: break
            have = {c: sum(q["criterion"] == c for q in self.pool.live()) for c, _ in self.crit}; tot = sum(p for _, p in self.crit) or 1
            short = ", ".join(f"{c} {max(0, round(target * p / tot) - have[c])}개" for c, p in self.crit)
            kinds = ", ".join(f"{k} {v}개 이상" for k, v in lack.items()) or "실현가능성·위험대응·차별성·수치근거를 고르게"
            used = [norm(q["proposal_quote"]) for q in self.pool.live() if q["proposal_quote"]]
            fresh = [x for x in proposal_items(self.proposal) if not any(u in norm(x) or norm(x) in u for u in used)]
            hint = ("\n\n[아직 질문이 없는 제안서 문장] (여기에서 먼저 만든다)\n" + "\n".join(f"- {x}" for x in fresh[(r - 1) * 7 % max(len(fresh), 1):][:30])) if fresh else ""
            user = self._head(talk + "\n" + self.proposal) + f"\n\n[발표 전체]\n{talk}\n\n[이미 있는 질문]\n{self.pool.listing()}{hint}\n\n[이번에 할 일]\n이미 있는 질문과 묻는 내용이 다른 질문을 {min(max(need, sum(lack.values())) + 4, 14)}개 더 만든다. 모자란 kind: {kinds}." + (f" 모자란 평가 항목: {short}." if short else "") + " 틀린 점(불일치·요건위반)은 만들지 않는다. 제안서의 아직 안 다룬 문장과 표의 행을 먼저 쓴다."
            d, secs = await self._make(user); n = self.pool.add(d, self.at(), f"보충 {r}")
            self._changed({"stage": f"보충 {r}", "call_s": round(secs, 2), "added": n})
            if n <= 2 and target - len(self.pool.live()) > 0 and self.pool.per_quote < 4:
                self.pool.per_quote += 1; empty = 0; continue          # a short proposal: allow another DIFFERENT question on the same sentence (wording duplicates are still dropped)
            empty = empty + 1 if n == 0 else 0
            if empty >= 2: break

    async def finish(self, talk: str | None = None, target: int = TARGETS[30]):
        """The talk is over: materials, sentence check, skipped / newly promised, one more look at wrong points, top-up. `talk` is the
        final full transcript, when there is one; something much shorter than what already arrived is taken to be a fragment and ignored."""
        async with self.lock:
            if talk and len(norm(talk)) >= 0.8 * len(norm(self.talk)):       # the final transcript wins over the pieces (it has the last words, spliced)
                self.talk = ""; self._hear(" ".join(msentences(talk)))
            if self.proposal_missing and self.talk: self.proposal = self.talk; self.pool.docs["제안서"] = norm(self.talk); self.pool.no_proposal = True          # the questions' quotes are checked against it
            early = asyncio.ensure_future(self.add_materials()) if self.materials else None      # rows already here: checked beside the sentence check
            if self.talk:
                self.stage = "발표 후 검수"; await self._audit(); await self._confirm("틀린 점 재확인(검수)")
                shown = {q["id"] for q in self.pool.live()}
                user = self._head(self.talk + "\n" + self.proposal) + f"\n\n[발표 전체]\n{self.talk}\n\n[이미 있는 질문]\n{self.pool.listing()}\n\n[대기 질문]\n" + "\n".join(f"{q['id']}. {q['question']}" for q in self.pool.live()) + "\n\n[이번에 할 일]\n발표가 끝났다. (1) 제안서에는 있는데 발표에서 빠지거나 한 줄로 넘어간 내용(짧게넘어감)을 제안서 항목을 하나씩 대조해 찾는다. 이때 proposal_quote를 채운다. (2) 제안서에 없는데 발표에서 새로 한 약속(새약속)을 모두 찾는다. 이때 talk_quote를 채운다. 대기 질문도 다시 확인한다."
                d, secs = await self._make(user, UPDATE); at = self.at()
                self.pool.update(d, shown, self.talk, at); self._changed({"stage": "빠짐·새 약속 점검", "call_s": round(secs, 2), "added": self.pool.add(d, at, "빠짐·새 약속 점검")})
            await self._confirm("틀린 점 재확인")
            if early: await early
            self._dedupe_later()                                    # what exists already, beside the top-up
            if self.__dict__.get("agents_task") is not None: await asyncio.gather(self.agents_task, return_exceptions=True)      # theirs count toward the target
            await self._topup(target)
            await self._confirm("틀린 점 재확인(보충)")
            self._attach_all()
            await self._dedupe_done()
            if getattr(self, "panel", False):
                from .panel import supervise
                await supervise(self)
            self.stage = "준비 완료"; self.done = True
            if self.on_change: self.on_change()

HEDGE_S = 22.0        # no answer by then: send the same request once more and take whichever answers first (normal calls take 2 to 17 s)
CALL_TIMEOUT_S = 45.0

async def hedged(make, after: float = HEDGE_S, note=lambda why: None):
    """One stalled request must not hold the whole queue (seen 2026-12-01: a request got no answer for 60 s before the retry).
    A second copy is sent when the first is slow or fails; a rejected setting is raised at once, since a copy would be rejected too."""
    first = asyncio.ensure_future(make()); pending = {first}
    try:
        done, _ = await asyncio.wait(pending, timeout=after)
        if done:
            ex = first.exception()
            if ex is None: return first.result()
            if "reasoning" in str(ex): raise ex
            note(f"retry after {type(ex).__name__}"); pending = set()
        else: note("slow: second request sent")
        pending.add(asyncio.ensure_future(make())); last = None
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t.exception() is None: return t.result()
                last = t.exception()
        raise last
    finally:
        for t in pending:
            if not t.done(): t.cancel()

class CloudAsk:
    """The app's OpenAI caller for question generation: JSON in, JSON out, the lowest reasoning effort the model accepts. Token use is recorded."""
    def __init__(self, model: str, max_out: int = 4000):
        from openai import AsyncOpenAI
        self.model = model; self.c = AsyncOpenAI(timeout=CALL_TIMEOUT_S, max_retries=0); self.max_out = max_out; self.slow: list[str] = []; self._effort = None; self.gate = asyncio.Semaphore(6)
    async def __call__(self, system: str, user: str) -> dict:
        from .llm import parse_json
        from .usage import record
        last = None
        for effort in ([self._effort] if self._effort is not None else [{"reasoning_effort": "minimal"}, {"reasoning_effort": "low"}, {}]):
            try:
                async with self.gate:
                    r = await hedged(lambda: self.c.chat.completions.create(model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                                                                           response_format={"type": "json_object"}, max_completion_tokens=self.max_out, **effort),
                                     note=lambda why: (self.slow.append(why), print("[live questions]", why, flush=True)))
                self._effort = effort; record(self.model, getattr(r, "usage", None), "질문 생성")
                return parse_json(r.choices[0].message.content or "")
            except Exception as ex:
                last = ex
                if "reasoning" not in str(ex): raise
        raise last

# ---------- into the Q&A queue ----------
LIVE_BASE = 0.984             # under the user's own (0.99) and wrong-last-time (0.985) questions, above everything generic
LIVE_STEP = 0.0003

def sync_queue(eng, lq) -> int:
    """Bring the waiting ranked questions in the engine's queue up to date. Pulled whenever the engine is about to pick a question, so
    whatever arrived since (talk chunks, analysis rows, even during the Q&A) counts from the next question on. Never re-asks."""
    if lq is None: return 0
    items = lq.askable(eng.__dict__.setdefault("order_seed", random.getrandbits(32)))          # a new draw for each practice
    before = eng.__dict__.get("asked_before", set()); skip = eng.__dict__.get("same_skip", set())
    sig = (tuple((q["id"], q["rank"], q["question"], q.get("evaluator"), tuple(q.get("same_as", ()))) for q in items), len(skip))
    if sig == eng.__dict__.get("_live_sig"): return len(items)
    eng.__dict__["_live_sig"] = sig
    mine = [q for q in eng.queue.items if q.source == "live"]
    asked = [q for q in mine if q.status != "pending"]
    done_ids = {q.live["id"] for q in asked}; done_quotes = {norm(q.live["talk_quote"]) for q in asked if q.live["talk_quote"]}
    checked_quotes = {norm(q.live["talk_quote"]) for q in asked if q.live["talk_quote"] and not q.live.get("quick")}
    eng.queue.items = [q for q in eng.queue.items if not (q.source == "live" and q.status == "pending")]
    old_ids = {q["id"] for q in lq.pool.live() if q["question"] in before} if hasattr(lq, "pool") else set()
    fresh = [x for x in items if x["question"] not in before and not old_ids & set(x.get("same_as", ()))]
    if fresh: items = fresh                                              # a new practice starts with what was not asked before; when all were, they may come again
    if not eng.asked_texts and items and items[0]["rank"] == 1:          # what was asked before may have taken the opening away: still open gently
        calm = next((x for x in items if x["rank"] > 1), None)
        if calm: items = [calm] + [x for x in items if x is not calm]
    def askable_now(x):
        if x["id"] in skip or done_ids & set(x.get("same_as", ())): return False
        return not (x["id"] in done_ids or (x["talk_quote"] and norm(x["talk_quote"]) in (checked_quotes if x["rank"] == 1 else done_quotes)) or any(same_question(x["question"], a.text) for a in asked) or x["question"] in eng.asked_texts)
    items_now = [x for x in items if askable_now(x)]
    if getattr(lq, "panel", False):                                       # the order across evaluators: rank first, fewest asked first among equal ranks
        from .panel import order_turns, owner_of
        opened: dict = {}
        for a in asked: opened[owner_of(a.live)] = opened.get(owner_of(a.live), 0) + 1
        items_now = order_turns(items_now, opened)
    n = 0
    for x in items_now:
        quote = x["proposal_quote"] or x["talk_quote"] or x.get("rfp_quote", "")
        q = Question(x["question"], Action.SWITCH, None, round(LIVE_BASE - LIVE_STEP * n, 6), "live", quote)
        q.live = x; q.ref_text = quote; q.reason = f"{x['rank']}순위 · {x['kind']}" + (f" · {x['criterion']}({x['points']}점)" if x["criterion"] else "")
        eng.queue.items.append(q); n += 1
    if n:
        eng.has_plan = True                                                 # generic bank questions move behind the ranked ones
        for q in eng.queue.items:
            if q.status != "pending": continue
            if q.source == "bank" and q.priority > 0.6: q.priority = 0.55
            if q.source == "passage" and not asked and not eng.asked_texts: q.status = "discarded"       # a ranked question opens instead of the generic opener
    return n

def question_meta(q) -> dict | None:
    """What is stored with every asked question: quote, rank, kind, RFP criterion and points."""
    x = getattr(q, "live", None)
    return None if not x else {k: x.get(k) for k in ("rank", "kind", "criterion", "points", "proposal_quote", "talk_quote", "rfp_quote", "material_id")}

def from_materials_text(full: str):
    """(rfp, proposal, talk, crit) from the labelled upload text, or None when there is no proposal to ask about."""
    mats = split_materials(full)
    body = lambda *types: "\n".join(m.text for m in mats if m.type in types)
    proposal = body("제안서") or body("발표자료")
    if not proposal or not any(m.type in ("RFP", "제안서", "발표자료") for m in mats): return None
    rfp = body("RFP")
    return rfp, proposal, body("발표 전사"), criteria(split_materials(f"[RFP: r]\n{rfp}")) if rfp else []
