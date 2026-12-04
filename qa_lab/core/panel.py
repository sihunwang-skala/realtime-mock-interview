"""The panel: six evaluator agents and one supervisor.
An agent is its own instructions and its own model calls: it makes questions from its viewpoint (all six side by side, in the
background), writes the follow-ups while it is the one asking, and comments on the answers it received.
The supervisor gives every shared question one owner (one call for a batch); in code, the asking order across evaluators is decided by rank (see order_turns), not handed out by turn.
Wrong points are found once by the shared fact check and checked again; an agent never calls anything wrong by itself."""
from __future__ import annotations
import asyncio, re, time
from .evaluators import ALL, BY_KEY, DEFAULT, evaluator_of
from .interjection import _kw

# The detailed examiner roles are not separate agents: they are the VIEWPOINTS of one of six (the owner's grouping, 2026-12-01).
LENSES = {
    "business": (("사업총괄", "사업 이해 추진 전략 목표 기대효과"), ("발주부서", "요구사항 충족 현업 적용 업무 변화"), ("프로젝트 관리", "일정 마일스톤 산출물 위험 변경 관리"), ("경영진", "투자 효과 우선순위 차별성"),
                 ("품질관리", "품질 기준 시험 검수 측정 방법"), ("현업 사용자", "사용 편의 교육 전환 업무 공백"), ("성과관리", "성과지표 기준값 측정 주기"), ("혁신", "새로운 약속 실현 가능성 확장성")),
    "tech": (("아키텍처", "전체 구조 설계 선택 확장성"), ("개발", "기능 구현 개발 방법론 유지보수"), ("데이터", "데이터 이관 정합성 백업"), ("AI", "모델 선택 정확도 측정 환각 학습 데이터"),
             ("인프라", "서버 네트워크 용량 산정 배포"), ("성능·안정성", "응답시간 동시접속 장애 복구 부하"), ("연계", "기존 시스템 연동 인터페이스 표준"), ("운영", "안정화 모니터링 하자보수 인수인계"), ("화면·접근성", "사용 흐름 웹 접근성 사용성 검증")),
    "security": (("정보보안", "인증 권한 암호화 취약점 침해 대응"), ("개인정보", "개인정보 수집 보관 파기 위탁 법 준수"), ("법무", "지식재산권 책임 범위 라이선스 하도급 계약"), ("AI 신뢰성", "편향 설명 가능성 사람의 확인 절차")),
    "price": (("원가", "비용 산정 근거 인건비 공수"), ("투자효과", "총소유비용 연간 운영비 회수 기간"), ("구매·조달", "계약 조건 납품 범위 추가 비용")),
    "people": (("인력", "투입 인력 확보 이탈 대응 역할 분담"), ("교육·기술이전", "교육 계획 기술이전 매뉴얼"), ("협력·상생", "컨소시엄 역할 하도급 관리 협력")),
    "external": (("학술 자문", "방법의 타당성 근거 자료 한계 검증"), ("공공 감사", "근거 추적 가능성 절차 준수 기록"))}
# temper: how it listens. digs: what its follow-ups go after. (Speed and voice are in evaluators.py.)
TEMPER = {
    "business": ("차분하고 전체를 본다. 계획이 목표로 이어지는지 확인한다.", "목표와 계획의 연결, 일정이 밀릴 때의 결정"),
    "tech": ("꼼꼼하고 직설적이다. 구현 방법이 말로만 있으면 넘어가지 않는다.", "작동 원리, 수치의 측정 조건, 실패했을 때의 동작"),
    "security": ("신중하고 빈틈을 싫어한다. 지키겠다는 말보다 어떻게 확인하는지를 본다.", "통제 방법, 확인 기록, 사고가 났을 때의 책임과 절차"),
    "price": ("실리적이고 간결하다. 금액과 범위의 근거를 따진다.", "산정 전제, 빠진 비용, 늘어날 때 누가 부담하는지"),
    "people": ("부드럽지만 구체적이다. 누가 언제 맡는지를 본다.", "담당과 투입 시점, 사람이 빠졌을 때의 대신"),
    "external": ("정중하고 비판적이다. 근거가 어디에서 왔는지를 본다.", "근거의 출처, 검증 방법, 적용되지 않는 경우")}
CHARTER = {k: ", ".join(f"{n}({w})" for n, w in v) for k, v in LENSES.items()}
PER_AGENT = 3
WRONG_KINDS = ("불일치", "요건위반")
FOUND = 12                # proposal sentences the search tool hands to an agent

def brief(key: str | None) -> str:
    e = BY_KEY.get(key or DEFAULT, BY_KEY[DEFAULT]); temper, digs = TEMPER[e.key]
    return f"[평가위원]\n당신은 {e.name}이다. 보는 것: {CHARTER[e.key]}\n성격: {temper}\n꼬리질문에서 파고드는 것: {digs}\n성격은 무엇을 확인하는지에만 드러낸다. 항상 정중한 존댓말을 쓰고 빈정대거나 몰아붙이지 않는다."

# ---------- tools: plain code, run before the agent's call (no extra model turn, so nothing gets slower during the practice) ----------
def find_sentences(proposal: str, key: str, k: int = FOUND) -> list[str]:
    """Search tool: the proposal items that share the most words with this agent's viewpoints. Nothing shared: nothing returned."""
    from .live_questions import proposal_items
    words = _kw(" ".join(w for _, w in LENSES[key]))
    scored = [(len(words & _kw(x)), i, x) for i, x in enumerate(proposal_items(proposal))]
    return [x for n, i, x in sorted(scored, key=lambda t: (-t[0], t[1]))[:k] if n]

def figures_in(sentences: list[str], k: int = 15) -> list[str]:
    """Figure tool: every number with its unit in those sentences, so the agent can ask for its basis."""
    out: list[str] = []
    for x in sentences:
        for m in re.findall(r"\d[\d,.]*\s?(?:%p?|개월|시간|분|초|일|주|년|명|건|회|억 ?원|만 ?원|원|대|TB|GB)?", x):
            if m.strip() and m.strip() not in out: out.append(m.strip())
    return out[:k]

TASK = """[이번에 할 일]
당신의 관점에서만 물을 수 있는 질문을 0~{n}개 만든다. kind는 핵심주장, 실현가능성, 위험대응, 차별성, 새약속, 수치근거 중에서 쓴다.
틀린 점(불일치·요건위반)은 만들지 않는다. [이미 있는 질문]과 묻는 내용이 같은 것은 만들지 않는다.
questions의 각 항목에 lens를 더해, 어느 세부 관점에서 묻는지 [평가위원]의 '보는 것'에 있는 이름 하나를 쓴다. [찾은 문장]과 [그 문장의 수치]를 먼저 살핀다.
자료에 당신이 볼 내용이 없으면 질문을 만들지 않는다(억지로 채우지 않는다). 성별·나이·출신·가족 같은 개인 속성은 묻지 않는다."""

async def agent_questions(lq, key: str, n: int = PER_AGENT) -> int:
    """One agent, one call. Its questions pass the same quote checks as every other question, and carry its name."""
    t = time.monotonic()
    found = find_sentences(lq.proposal, key)
    tools = "[찾은 문장]\n" + ("\n".join(f"- {x}" for x in found) or "없음") + f"\n\n[그 문장의 수치]\n{', '.join(figures_in(found)) or '없음'}"
    user = lq._head(CHARTER[key] + " " + lq.talk) + f"\n\n{tools}\n\n[발표 전체]\n{lq.talk or '아직 발표 전이다.'}\n\n[이미 있는 질문]\n{lq.pool.listing()}\n\n" + TASK.format(n=n)
    d, _ = await lq._make(user, brief(key))
    rows = d.get("questions") if isinstance(d.get("questions"), list) else []
    d = {**d, "questions": [r for r in rows if isinstance(r, dict) and r.get("kind") not in WRONG_KINDS][:n]}
    before = set(lq.pool.q); added = lq.pool.add(d, lq.at(), f"위원 {key}", owner=key)
    names = [n for n, _ in LENSES[key]]; lens = {str(r.get("question", "")).strip(): r.get("lens") for r in d["questions"]}
    for i in set(lq.pool.q) - before:
        row = lq.pool.q[i]; row["evaluator"] = key; row["made_by"] = key
        if lens.get(row["question"]) in names: row["lens"] = lens[row["question"]]
    lq._changed({"stage": f"위원 {BY_KEY[key].name}", "call_s": round(time.monotonic() - t, 2), "added": added})
    return added

async def all_agents(lq):
    """Side by side. One that fails loses only its own questions."""
    jobs = [agent_questions(lq, e.key) for e in ALL]
    if getattr(lq, "external", False):                                # outside research (papers): its own step, beside the agents
        from .external import run_external
        jobs.append(run_external(lq))
    await asyncio.gather(*jobs, return_exceptions=True)
    await supervise(lq)

SUPERVISE_SYS = """당신은 평가위원회의 진행자다. [질문]마다 가장 잘 맞는 담당 위원을 한 명 정한다. 질문의 낱말이 아니라 무엇을 확인하려는지로 정한다.
[위원]
""" + "\n".join(f"- {e.key}: {e.name} / {CHARTER[e.key]}" for e in ALL) + """
JSON만: {"items":[{"n":1,"key":"tech"}]}"""

async def supervise(lq):
    """Owners for the questions the shared steps made. Until it answers, the owner comes from the words of the question."""
    todo = [q for q in lq.pool.live() if not q.get("evaluator")]
    if not todo: return
    d = await lq._safe(lq.check, SUPERVISE_SYS, "[질문]\n" + "\n".join(f"{i + 1}. {q['question']}" for i, q in enumerate(todo)))
    for v in d.get("items") if isinstance(d.get("items"), list) else []:
        try: i = int(v["n"]); key = v["key"]
        except Exception: continue
        if 1 <= i <= len(todo) and key in BY_KEY: todo[i - 1]["evaluator"] = key

def owner_of(row: dict) -> str:
    return row.get("evaluator") or evaluator_of(row.get("question", ""))

STREAK = 2               # one evaluator may ask this many in a row, only while another one has a question of the same rank waiting

def order_turns(rows: list[dict], asked: dict | None = None, streak: int = STREAK) -> list[dict]:
    """The asking order across evaluators. It is the rank order (the most important question first); an evaluator with no question
    says nothing, and nothing is handed out by turn. Two small rules only: nobody asks `streak` questions in a row while another
    evaluator waits with a question of the same rank, and among equal ranks the evaluator who has asked least so far goes first
    (so inside one rank it works out close to taking turns, without forcing anyone to speak).
    asked: how many new topics each evaluator has already opened in this practice."""
    left = list(rows); done = dict(asked or {}); out: list[dict] = []
    while left:
        top = left[0]["rank"]; same = [r for r in left if r["rank"] == top]
        last = [owner_of(r) for r in out[-streak:]]
        blocked = len(last) == streak and len(set(last)) == 1 and last[0] is not None
        pool = [r for r in same if not (blocked and owner_of(r) == last[0])] or same
        pick = min(pool, key=lambda r: (done.get(owner_of(r), 0), left.index(r)))            # least asked first, then rank order
        left.remove(pick); out.append(pick); done[owner_of(pick)] = done.get(owner_of(pick), 0) + 1
    return out

