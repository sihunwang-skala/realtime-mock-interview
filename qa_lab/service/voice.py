"""One voice Q&A practice over a WebSocket, speaking the screen's own protocol (frontend/src/types/qa.ts).
ONLY the event types listed there are sent: the screen's state rules have no default branch, so an unknown event breaks it.
Order per question: AGENT_THINKING -> QUESTION_STARTED -> AGENT_SPEAKING started -> audio -> synth_done -> done.
Button mode: silence never ends an answer. While the person speaks, pieces are transcribed in the background, so little is left at the button."""
from __future__ import annotations
import array, asyncio, collections, math, re, time
from ..contracts import Action, Question, Requirement
from ..core.engine import QAEngine, MAX_FU
from ..core.llm import make_llm
from ..core.passage import split_passage, PASSAGE_GEN_SYS, MAX_CHARS
from ..core.coverage import Coverage
from ..core.answer_analyzer import AnswerAnalyzer
from ..core.interjection import make_policy
from ..core.contracts_util import synthetic_assessment
from ..core.live_questions import question_meta
from ..core import ledger as LD
from ..core.evaluators import ALL, evaluator_of, voice_of, BY_KEY
from ..core.panel import brief, owner_of
from ..core.reaction import Reactions, kind_for
from ..core.user_questions import add_converted, quick_convert, ref_for, MAX_USER_Q
from .speech import IN_RATE, OUT_RATE

FRAME = IN_RATE // 50 * 2            # 20 ms of PCM16
FORCE_S = 7.0                        # speech without a pause is cut here, so at the button at most about this much is untranscribed
PAUSE_S = 0.7
PARTIAL_S = 4.0
MAX_ANSWER_S = 240.0
TTS_TRIES = 3                        # a voice request that fails before any sound is tried again (a single hiccup used to end the whole practice)
TTS_RETRY_S = 0.4
MAX_PACE = 1.5                       # sound arriving faster than this multiple of real time is dropped (a client cannot start many transcriptions by sending a long answer at once)
PACE_BURST_S = 3.0                   # ... after this much head start
STT_HEDGE_S = 1.0                    # a transcription not back after this long gets a second identical call; whichever answers first is used (the slow call is the tail of the wait after the button)
STT_AT_ONCE = 8                      # transcriptions running at the same time, all practices together
MAX_IJ_STREAK = 2                    # answers cut in on in a row: after two, the next answer is not interrupted (until one is answered through to the button)
INTRO_WAIT_S = 1.0                   # how long a first appearance waits for the evaluator's introduction (made ahead; it is dropped, and tried again next time, if it is not ready)
UNHEARD_LIMIT = 3                    # answers in a row with nothing heard: the microphone is the problem, say so
END_STT_S = 8.0                      # how long the end of a practice waits for the last words
SILENCE_S = 7.0                      # this long without any sound while answering: the evaluator cuts in (our own setting, not a published standard)
SILENCE_REASK = "질문을 다시 말씀드리겠습니다."                                  # what an evaluator does when the presenter says nothing: ask again, no coaching
SILENCE_SKIP = "답변이 없으셔서 다음 질문으로 넘어가겠습니다."                    # and when there is still nothing: go on to the next question
NO_SOUND_RMS = 40.0                  # quieter than this the whole time: nothing is coming in at all
SPEECH_X = 3.0                       # for the silence timer only: speech must stand 3x above the room's own noise (a laptop mic with auto gain is rarely below VOICED_RMS)
SPEECH_CAP = 1500.0                  # ... but never ask for more than this
SPEECH_RUN = 5                       # ... for at least 5 frames (100 ms) in a row: a click or a cough does not count as an answer
VOICED_RMS = 250.0                   # PCM16: quieter than this is treated as silence (no call is made for silent audio)
FOLLOW = (Action.DEEPEN, Action.CLARIFY, Action.VERIFY, Action.CHALLENGE)
INTERJECTION_ACTION = {"contradiction_rfp": Action.CHALLENGE, "contradiction_prior": Action.CHALLENGE, "off_topic": Action.CLARIFY, "repetition": Action.CLARIFY, "unsupported": Action.VERIFY}
# Before the real questions (START): mic_test=true -> a mic check; warmup=true -> the mic check and two general practice questions.
# Nothing of them is graded or recorded. What was heard is sent back (ANSWER_COMPLETED), so the person sees whether the mic works.
MIC_TEST = "마이크를 확인할게요. 소리가 잘 들리는지 '안녕하세요'라고 말씀해 주세요. 다 말씀하셨으면 '답변 끝내기' 버튼이나 스페이스를 눌러 주세요."
WARMUP = ("잘 들렸어요. 이제 연습 질문입니다. 좋아하는 음식 하나를 한 문장으로 말씀해 주세요.",
          "좋아요. 한 번 더 해 볼게요. 오늘 하루 중 가장 기억에 남는 일을 한 문장으로 말씀해 주세요.")
OPENING_FALLBACK = "이번 제안에서 가장 핵심이 되는 방식 하나와 그 근거를 말씀해 주시겠어요?"
_GATE: list = []
async def transcribe_hedged(stt, pcm: bytes, hint: str = "", hedge_s: float = STT_HEDGE_S) -> str:
    """One transcription, with a second identical call started if the first is slow. The first good answer wins and the other is cancelled:
    a single slow call (3+ s now and then) no longer decides how long the person waits."""
    first = asyncio.ensure_future(stt.transcribe(pcm, hint))
    pending = {first}
    try:
        done, _ = await asyncio.wait(pending, timeout=hedge_s)
        if first in done: return first.result()
        pending.add(asyncio.ensure_future(stt.transcribe(pcm, hint)))
        error = None
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task.exception() is None: return task.result()
                error = task.exception()
        raise error
    finally:
        for task in pending: task.cancel()
        if not first.done(): first.cancel()


def _stt_gate() -> asyncio.Semaphore:
    if not _GATE: _GATE.append(asyncio.Semaphore(STT_AT_ONCE))
    return _GATE[0]

def rms(frame: bytes) -> float:
    a = array.array("h"); a.frombytes(frame[: len(frame) // 2 * 2])
    return math.sqrt(sum(x * x for x in a) / len(a)) if a else 0.0

_PARTICLE = re.compile(r"(으로써|으로서|에서는|에게는|으로|에서|에게|까지|부터|처럼|보다|하며|하고|한다|합니다|은|는|이|가|을|를|과|와|도|의|에|로)$")
_COMMON = {"제안", "사업", "운영", "관리", "제공", "계획", "방안", "경우", "대한", "위한", "통해", "기준", "이상", "이내", "구성", "수행", "내용", "있다", "한다", "실시"}

def speech_hint(passage: str, k: int = 25, max_chars: int = 220) -> str:
    """The documents' frequent terms, written as a sentence (a bare word list gets read back as the transcript on noise)."""
    from collections import Counter
    c = Counter()
    for w in re.findall(r"[가-힣]{3,12}|[A-Za-z][A-Za-z0-9\-]{2,}", passage or ""):
        w = _PARTICLE.sub("", w) if re.match(r"[가-힣]", w) else w
        if len(w) >= 3 and w not in _COMMON: c[w] += 1
    out, size = [], 0
    for w, n in c.most_common(k * 2):
        if n < 2 or len(out) >= k or size + len(w) + 2 > max_chars: break
        out.append(w); size += len(w) + 2
    return f"제안 발표 질의응답의 답변입니다. {', '.join(out)} 같은 용어가 나올 수 있습니다." if out else ""

def doc_words(passage: str) -> set[str]:
    return {_PARTICLE.sub("", w) for w in re.findall(r"[가-힣]{3,12}", passage or "")} | set(re.findall(r"[가-힣]{3,12}", passage or ""))

def heal_spacing(text: str, vocab: set[str]) -> str:
    """Speech-to-text splits compounds the documents write as one word ("배송 풀" for "배송풀"), which breaks term and number matching.
    Two neighbours are joined only when the joined word is in the documents and at least one part is not a word of theirs by itself."""
    words = text.split(); out: list[str] = []; i = 0
    while i < len(words):
        a = words[i]; b = words[i + 1] if i + 1 < len(words) else ""
        if b and re.fullmatch(r"[가-힣]+", a) and re.match(r"[가-힣]+", b):
            tail = re.match(r"[가-힣]+", b).group(0); stem = _PARTICLE.sub("", tail) or tail
            if a + stem in vocab and (len(a) < 2 or len(stem) < 2): out.append(a + b); i += 2; continue
        out.append(a); i += 1
    return " ".join(out)

def build_engine(talk, llm=None) -> QAEngine:
    """The product engine on this talk's documents, with its ranked questions. No question bank: the ranked ones are the prepared ones."""
    if llm is None:
        llm = make_llm(talk.llm); llm.helper = talk.helper
    eng = QAEngine(llm, [], strategy="two_track", interjection="rule")
    text = talk.passage[:MAX_CHARS]
    eng.all_reqs = [Requirement(f"G{i+1}", s[:300], 2) for i, s in enumerate(split_passage(text, 1500))]; eng._dfc = {}
    eng.reqs = [Requirement(f"P{i+1}", s[:300], 2) for i, s in enumerate(split_passage(text))]; eng.cov = Coverage(eng.reqs)
    eng.analyzer = AnswerAnalyzer(eng.fast, eng.reqs); eng.policy = make_policy("rule", eng.fast, eng.all_reqs); eng.gen_sys = PASSAGE_GEN_SYS
    if hasattr(eng.policy, "max_secs"): eng.policy.max_secs = None          # no cut-in for a long answer: a long answer is not a problem by itself
    if getattr(eng.policy, "guard", None) is not None: eng.policy.guard.load(text)
    eng.keep_going = True; eng._bank = {"qs": [], "done": True, "exhausted": True, "llm": None}; eng._bank_i = 0
    eng.live = talk.lq
    eng.vocab = getattr(getattr(talk.lq, "pool", None), "vocab", None)          # follow-ups made while speaking pass the same mishearing filter
    return eng

def loudness(pcm: bytes) -> float:
    """How loud the loud parts were (95th of 100 frames): one click or a long silence does not decide it."""
    got = sorted(rms(pcm[i:i + FRAME]) for i in range(0, len(pcm) - FRAME + 1, FRAME))
    return got[int(0.95 * (len(got) - 1))] if got else 0.0

def why_unheard(failed: bool, seconds: float, level: float) -> str:
    """Said to the person before the question is asked again: what went wrong, as far as the recording shows it."""
    if failed: return "받아쓰기에 문제가 생겼어요."
    if seconds < 1.5: return "답변이 너무 짧게 녹음됐어요."
    if level < NO_SOUND_RMS: return "마이크 소리가 들어오지 않았어요."
    if level < VOICED_RMS: return "소리가 작게 들렸어요."
    return "말씀을 알아듣지 못했어요."

class VoiceSession:
    def __init__(self, talk, eng, stt, tts, send_event, send_audio):
        """send_event(dict) and send_audio(bytes) are coroutines that keep their order."""
        self.talk = talk; self.evaluator: str | None = None; self.e = eng; self.hint = speech_hint(talk.passage); self.vocab = doc_words(talk.passage); self.stt = stt; self.tts = tts; self._event = send_event; self._audio = send_audio
        self.state = "ready"; self.silent_s = 0.0; self.silence_n = 0; self.carry = ""; self.carry_s = 0.0; self.warm_on = False; self.warm_i = 0; self.warm_cur = ""; self.warm_seq: tuple = (); self.typed: list[str] = []; self.turns: list[dict] = []; self.cache: dict[str, asyncio.Task] = {}; self.speaking: asyncio.Task | None = None
        self.unheard = 0; self.tasks: set = set(); self.open_answer = False; self.reactions = Reactions(); self.reacted = False; self._reset_audio()
        self.introduced: set[str] = set()                          # evaluators who have said who they are in this practice

    def _bg(self, coro):
        t = asyncio.create_task(coro); self.tasks.add(t); t.add_done_callback(self.tasks.discard); return t

    # ---------- commands ----------
    async def command(self, d: dict):
        cmd = d.get("cmd")
        if cmd == "START" and self.state == "ready":
            mine = [" ".join(str(x).split())[:500] for x in (d.get("my_questions") or [])][:MAX_USER_Q] if isinstance(d.get("my_questions"), list) else []
            self.e.asked_before = {t.get("question") for t in self.talk.answers if t.get("question")}          # earlier practices on this presentation
            if mine:
                items = [{"raw": m, "q": quick_convert(m), "ref": ref_for(self.talk.passage, m)} for m in mine if m]
                add_converted(self.e, items, keep_wording=True); self.typed = [it["q"] for it in items if it["q"]]
                self.talk.prepare_my_answers([it["q"] for it in items if it["q"]])          # for the report: asked wording, answered beside the practice
            self.mine_typed = {"".join(m.split()) for m in mine}
            seq = ((MIC_TEST,) if d.get("warmup") is True or d.get("mic_test") is True else ()) + (WARMUP if d.get("warmup") is True else ())
            if seq:                                                     # mic check and/or two general questions first: nothing of them is graded or recorded
                self.warm_seq = seq; self.warm_on = True; self.warm_i = 0; self.state = "asking"; await self._ask_warm(); return
            await self._first_real()
        elif cmd == "START_ANSWER" and self.state in ("asking", "waiting"):
            self._reset_audio(); self.state = "listening"; self.answer_t0 = time.monotonic(); self.open_answer = True
            self.e.start_answer(self.e.cur); self._drop_twins_and_ahead()
        elif cmd == "FINISH_ANSWER" and self.state == "listening":
            self.state = "deciding"; await self._finish(time.monotonic())

    def _drop_twins_and_ahead(self):
        if self.warm_on: return                                           # nothing is prepared ahead while the practice questions run
        self._bg(self._voice_ahead()); self._bg(self._drop_twins(self.e.cur))

    async def _first_real(self, note: str = ""):
        """The real first question: wrong ones from earlier practices come first, then the ranked ones."""
        self.state = "asking"; await self._event({"type": "AGENT_THINKING"})
        await self.talk.wait_grading()                               # the practice just before may still be being judged
        self._inject_review(getattr(self, "mine_typed", set()))
        q = self.e.first_question()
        if q is None:                                              # nothing prepared yet (the session started right after the documents)
            q = Question(OPENING_FALLBACK, Action.DEEPEN, None, 1.0, "passage", "", status="asked"); self.e._asked(q)
        for e in ALL: self._prepare_voice(f"{e.name}입니다.", e.key)           # every evaluator's introduction, voiced while the first question is spoken
        await self.ask(q.text, note=note, opening=True)

    async def _intro_audio(self, key: str) -> list:
        """The finished introduction ('가격·구매 평가위원입니다.') in that evaluator's voice. Not ready in time: nothing now, and it is tried again at the next appearance."""
        task, chunks, ready = self._prepare_voice(f"{BY_KEY[key].name}입니다.", key)
        try: await asyncio.wait_for(asyncio.shield(task), INTRO_WAIT_S)
        except Exception: pass
        if not (task.done() and not task.cancelled() and not task.exception() and chunks): self.introduced.discard(key); return []
        return list(chunks)

    async def _ask_warm(self, note: str = "", repeat: bool = False):
        self.warm_cur = self.warm_seq[self.warm_i]
        await self.ask(self.warm_cur, repeat=repeat, note=note, forced="business", warm=True)
        if self.warm_i + 1 < len(self.warm_seq): self._prepare_voice(self.warm_seq[self.warm_i + 1], "business")          # the next practice question, voiced while this one is answered

    async def _finish_warm(self, text: str, failed: list, pressed: float):
        """An answer to a practice question: only whether it was heard matters. Said why when it was not (this is also the mic check)."""
        if self.state != "deciding": return
        self.open_answer = False
        if not text:
            self.unheard += 1; secs = self._meta()["seconds"]; why = why_unheard(bool(failed), secs, loudness(bytes(self.buf)))
            if self.unheard >= UNHEARD_LIMIT:
                await self._event({"type": "ERROR", "message": "받아쓰기가 계속 실패해요. 잠시 뒤 다시 시작해 주세요" if failed else f"{why} 세 번 연속 답변을 듣지 못했어요. 사용 중인 마이크를 확인한 뒤 다시 시작해 주세요"}); self.state = "closed"; return
            await self._ask_warm(note=f"{why} 다시 여쭙겠습니다.", repeat=True); return
        self.unheard = 0
        await self._event({"type": "ANSWER_COMPLETED", "text": text})
        self.warm_i += 1
        if self.warm_i < len(self.warm_seq): await self._ask_warm(); return
        self.warm_on = False
        await self._first_real()                                         # the real question starts at once, no word about the practice

    def _inject_review(self, typed: set):
        """Wrong, half-right and added questions from earlier practices come back; ones answered right twice never do."""
        led = self.talk.ledger; p = self.talk.practices + 1
        if not led.items: return
        LD.inject(self.e, led, p)
        for q in self.e.queue.items:                                     # typed again this time: asked once, as the person's own
            if q.source == "review" and "".join(q.text.split()) in typed: q.status = "discarded"

    def _meta(self) -> dict:
        """What the report needs to know about the question being answered."""
        secs = round(len(self.buf) / 2 / IN_RATE + self.carry_s, 1)
        row = getattr(self.e.cur, "live", None) or {}
        return {"evaluator": self.evaluator or "business", "lens": row.get("lens") if row.get("evaluator") == self.evaluator else None, "source": getattr(self.e.cur, "source", "") if self.e.cur else "", "external": row.get("external"), "noise_floor": round(getattr(self, "floor", 0.0)), "seconds": secs,
                "asked_at": getattr(self, "asked_at", None), "ended_at": time.monotonic()}

    async def _drop_twins(self, q):
        """While the person answers a question made on the spot, the waiting ones that would get the same answer are set aside."""
        lq = getattr(self.talk, "lq", None)
        if lq is None or q is None or getattr(q, "source", "") in ("live", "user") or not hasattr(lq, "same_as_asked"): return          # ranked ones are already judged together
        try: found = await lq.same_as_asked(q.text)
        except Exception: return
        if found: self.e.__dict__.setdefault("same_skip", set()).update(found)

    # ---------- speaking ----------
    async def _synth(self, text: str, voice: str, chunks: list, ready: asyncio.Event):
        try:
            for attempt in range(TTS_TRIES):
                try:
                    async for piece in self.tts.stream(text, voice=voice):
                        chunks.append(piece); ready.set()
                    return
                except asyncio.CancelledError: raise
                except Exception as ex:
                    print(f"[voice {self.talk.id}] voice failed ({attempt + 1}/{TTS_TRIES}): {type(ex).__name__} {str(ex)[:80]}", flush=True)
                    if chunks or attempt == TTS_TRIES - 1: raise                  # part of it was already sent: a second start would repeat words
                    await asyncio.sleep(TTS_RETRY_S)
        finally: ready.set()

    def _prepare_voice(self, text: str, evaluator: str | None = None):
        """Start (once) making the audio of a sentence in that evaluator's voice; it can be played while it is still being made."""
        key = (voice_of(evaluator or self.evaluator), text)
        if key not in self.cache:
            chunks: list = []; ready = asyncio.Event(); task = self._bg(self._synth(text, key[0], chunks, ready)); self.cache[key] = (task, chunks, ready)
        return self.cache[key]

    async def _voice_ahead(self):
        """While the person answers: voice what is likely to be said next, so it can start at once after the button."""
        while self.state == "listening":
            try:
                likely = []
                sp = getattr(self.e, "spec_fu", None)
                if sp and sp.get("say"): likely.append(sp["say"])
                canned = self.e.canned_followup("")
                if canned: likely.append(f"{self.e.lead_for(None)} {canned}".strip())
                self.e.sync_bank(); waiting = self.e.queue.pending()
                if self.e.cur is not None: self._prepare_voice(f"{SILENCE_REASK} {self.e.cur.text}")          # the question asked again after a silence
                for text in likely[:3]: self._prepare_voice(text)                                    # same evaluator as the one asking
                nxt = self._next_interrupter()
                for text in self.e.next_interjections(): self._prepare_voice(text, nxt)              # an interruption cannot be waited for: voiced in the voice of who would cut in
                for text in self.reactions.upcoming(): self._prepare_voice(text)
                if waiting: self._prepare_voice(waiting[0].text, self._owner(waiting[0].text, waiting[0]))          # a new question: its own evaluator
            except Exception: pass                                     # voicing ahead only saves time; it must never end the session
            await asyncio.sleep(0.5)

    def _interrupter(self, kind: str, words: str) -> str:
        """Who cuts in. A wrong figure or a broken requirement goes to the evaluator whose field it is. Any other interruption goes to
        the evaluator who has interrupted least so far in this practice, never to the one who is asking at the moment."""
        if kind.startswith("contradiction"):
            who = evaluator_of(words)
            if who != "business": return who
        pick = self._next_interrupter()
        counts = self.__dict__.setdefault("interrupts", {}); counts[pick] = counts.get(pick, 0) + 1
        return pick

    def _next_interrupter(self) -> str:
        """The evaluator who would cut in next (same rule as _interrupter, nothing counted). Used to voice the ahead-of-time lines."""
        counts = self.__dict__.get("interrupts", {}); busy = self.evaluator
        return min((e.key for e in ALL if e.key != busy), key=lambda k: (counts.get(k, 0), [e.key for e in ALL].index(k)))

    def _owner(self, text: str, q=None) -> str:
        """Whose question this is: the agent that made it or was given it, else the words of the question."""
        row = getattr(q, "live", None)
        if row: return owner_of(row)
        kept = getattr(q, "evaluator", "")
        return kept if kept in BY_KEY else evaluator_of(text)

    def _ready_audio(self, text: str) -> list:
        """The finished audio of a sentence made ahead of time, or nothing: a reaction is never waited for."""
        got = self.cache.get((voice_of(self.evaluator), text))
        return list(got[1]) if got and got[0].done() and not got[0].cancelled() and not got[0].exception() else []

    async def ask(self, text: str, followup: bool = False, interjection: bool = False, repeat: bool = False, note: str = "", forced: str | None = None, warm: bool = False, before: str = "", opening: bool = False):
        """note: said (and shown) before the question, e.g. why it is asked again. The question itself stays as it is.
        opening: the first real question, which is announced ('이제 본 질문 시작하겠습니다. ○○ 평가위원이 먼저 질문하겠습니다.'); an evaluator who speaks for the first time says who they are."""
        if not (interjection or repeat): self.silence_n = 0; self.carry = ""; self.carry_s = 0.0
        self.state = "asking"; self.asked_at = time.monotonic()                  # the thread's clock starts when the question starts
        if forced: self.evaluator = forced
        elif self.evaluator is None or not (followup or interjection or repeat):                                    # the same examiner carries on
            cur = self.e.cur; self.evaluator = self._owner(text, cur if cur is not None and cur.text == text else None)
        if getattr(getattr(self.talk, "lq", None), "panel", False): self.e.persona = brief(self.evaluator)                            # its follow-ups are written from its viewpoint
        intro = False
        if not warm and self.evaluator in BY_KEY and self.evaluator not in self.introduced:
            self.introduced.add(self.evaluator)
            if opening: note = f"{note} 이제 본 질문 시작하겠습니다. {BY_KEY[self.evaluator].name}이 먼저 질문하겠습니다.".strip()          # the announcement also says who it is
            elif not repeat: intro = True
        shown = f"{note} {text}" if note else text
        await self._event({"type": "QUESTION_STARTED", "text": shown, "followup": followup, "fu_type": ((getattr(self.e, "spec_fu", None) or {}).get("type") or "더 자세히") if followup else None,
                           "fu_depth": max(self.e.followups, 1) if followup else 0, "fu_max": MAX_FU, "interjection": interjection, "repeat": repeat, "evaluator": self.evaluator, "warmup": warm})
        head = self._ready_audio(before) if before else []
        if intro: head = head + await self._intro_audio(self.evaluator)
        self.speaking = self._bg(self._speak(shown, head))

    async def _speak(self, text: str, head: list | None = None):
        key = (voice_of(self.evaluator), text); entry = self.cache.get(key)
        if entry and entry[0].done() and (entry[0].cancelled() or entry[0].exception() or not entry[1]): del self.cache[key]
        task, chunks, ready = self._prepare_voice(text)
        i = 0; first = None; sent = 0
        if head:                                                       # the reaction starts at once; the question follows without a gap if it is ready
            first = time.monotonic(); await self._event({"type": "AGENT_SPEAKING", "state": "started"})
            if self.turns and "first_audio_s" not in self.turns[-1] and "pressed" in self.turns[-1]: self.turns[-1]["first_audio_s"] = round(first - self.turns[-1]["pressed"], 3)
            for piece in head: await self._audio(piece); sent += len(piece)
        while True:
            if i >= len(chunks):
                if task.done(): break
                ready.clear()
                if i >= len(chunks) and not task.done(): await ready.wait()
                continue
            if first is None:
                first = time.monotonic(); await self._event({"type": "AGENT_SPEAKING", "state": "started"})
                if self.turns and "first_audio_s" not in self.turns[-1] and "pressed" in self.turns[-1]: self.turns[-1]["first_audio_s"] = round(first - self.turns[-1]["pressed"], 3)
            await self._audio(chunks[i]); sent += len(chunks[i]); i += 1
        if first is None or (not task.cancelled() and task.exception()):
            await self._event({"type": "ERROR", "message": "질문 음성을 만들지 못했어요"}); self.state = "closed"; return
        await self._event({"type": "AGENT_SPEAKING", "state": "synth_done"})
        await asyncio.sleep(max(0.0, sent / 2 / OUT_RATE - (time.monotonic() - first)) + 0.2)      # until the screen has played it
        await self._event({"type": "AGENT_SPEAKING", "state": "done"})
        if self.state == "asking": self.state = "waiting"

    # ---------- listening ----------
    def _reset_audio(self):
        self.buf = bytearray(); self.cut = 0; self.scanned = 0; self.quiet = 0.0; self.voiced = False; self.pieces: list[asyncio.Task] = []
        self.partial_at = 0; self.partial_task = None; self.heard = ""; self.answer_t0 = 0.0; self.silent_s = 0.0; self.listen_t0 = time.monotonic()
        self.window = collections.deque(maxlen=150); self.run = 0; self.floor = 0.0          # the last 3 s of loudness: the room's own noise is its low end

    async def audio(self, data: bytes):
        if self.state != "listening" or len(self.buf) > MAX_ANSWER_S * IN_RATE * 2: return
        if (len(self.buf) + len(data)) / 2 / IN_RATE > (time.monotonic() - self.listen_t0) * MAX_PACE + PACE_BURST_S: return          # faster than speech can be spoken
        self.buf += data
        while self.scanned + FRAME <= len(self.buf):
            level = rms(bytes(self.buf[self.scanned:self.scanned + FRAME])); loud = level >= VOICED_RMS; self.scanned += FRAME
            self.window.append(level); self.floor = sorted(self.window)[len(self.window) // 10]
            self.run = self.run + 1 if level >= min(max(VOICED_RMS, SPEECH_X * self.floor), SPEECH_CAP) else 0
            if loud: self.voiced = True; self.quiet = 0.0
            else: self.quiet += 0.02
            if self.run >= SPEECH_RUN: self.silent_s = 0.0
            else: self.silent_s += 0.02
            if self.silent_s >= SILENCE_S:
                self.silent_s = 0.0; self._bg(self._silence_cut()); break          # once per stretch of silence
            length = (self.scanned - self.cut) / 2 / IN_RATE
            if self.voiced and ((self.quiet >= PAUSE_S and length >= 1.5) or length >= FORCE_S): self._cut_piece()
        if len(self.buf) - self.partial_at >= PARTIAL_S * IN_RATE * 2 and (self.partial_task is None or self.partial_task.done()):
            self.partial_at = len(self.buf); self.partial_task = self._bg(self._partial())

    async def _said_so_far(self) -> str:
        pieces, tail = list(self.pieces), bytes(self.buf[self.cut:])
        try:
            done = " ".join(x for x in await asyncio.gather(*pieces, return_exceptions=True) if isinstance(x, str) and x)
            extra = await self._hear(tail) if len(tail) > IN_RATE and rms(tail) >= VOICED_RMS / 2 else ""
        except Exception: return ""
        return heal_spacing(f"{done} {extra}".strip(), self.vocab)

    async def _silence_cut(self):
        """7 s of silence while answering. First time: the evaluator asks the question again (what was said so far is kept). Second time
        for the same question: with something said, the answer is over; with nothing said, the next question comes ("답변이 없으셔서…")."""
        if self.state != "listening": return
        if self.warm_on:                                               # a practice question: said why nothing was heard and asked again (counts toward the unheard limit)
            self.state = "deciding"; await self._finish_warm("", [], time.monotonic()); return
        t0 = self.answer_t0
        if self.silence_n >= 1:
            said = await self._said_so_far()
            if self.state != "listening" or t0 != self.answer_t0: return
            self.state = "deciding"
            if self.carry or said: await self._finish(time.monotonic())
            else: await self._skip_silent()
            return
        self.silence_n += 1
        said = await self._said_so_far()
        if self.state != "listening" or t0 != self.answer_t0: return
        self.carry = f"{self.carry} {said}".strip(); self.carry_s += round(len(self.buf) / 2 / IN_RATE, 1)
        self.state = "asking"; await self._event({"type": "AGENT_THINKING"})
        await self.ask(self.e.cur.text, repeat=True, note=SILENCE_REASK)

    async def _skip_silent(self):
        """Nothing was said through two stretches of silence: noted as not answered, and on to the next question."""
        self.open_answer = False; self.unheard += 1
        current = self.e.cur.text; meta = self._meta()
        if self.unheard >= UNHEARD_LIMIT:
            self.turns.append({"question": current, "answer": "", "stt_failed": False, "next": "", "unheard": "정적", **meta})
            await self._event({"type": "ERROR", "message": "계속 답변이 없어요. 사용 중인 마이크를 확인한 뒤 다시 시작해 주세요"}); self.state = "closed"; return
        self.e.answers.append(""); moved = self.e._pop_fresh()
        if moved is not None: self.e._asked(moved)
        self.turns.append({"question": current, "answer": "", "stt_failed": False, "next": moved.text if moved else current, "unheard": "정적", **meta})
        await self._event({"type": "AGENT_THINKING"})
        if moved is not None: await self.ask(moved.text, note=SILENCE_SKIP)
        else: await self.ask(current, repeat=True, note=SILENCE_REASK)

    def _cut_piece(self):
        end = self.scanned
        if self.quiet < PAUSE_S:                                       # forced cut: at the quietest moment of the last 1.5 s, so a word is rarely split
            lo = max(self.cut + IN_RATE * 2, end - int(1.5 * IN_RATE) * 2)
            spots = range(lo, end - FRAME * 5, FRAME)
            if spots: end = min(spots, key=lambda p: rms(bytes(self.buf[p:p + FRAME * 5]))) + FRAME * 2
        piece = bytes(self.buf[self.cut:end]); self.cut = end; self.voiced = False; self.quiet = 0.0
        self.pieces.append(self._bg(self._hear(piece)))

    async def _hear(self, pcm: bytes) -> str:
        async with _stt_gate():
            got = await transcribe_hedged(self.stt, pcm, self.hint)
        return "" if got and self.hint and (got in self.hint or "같은 용어가 나올 수" in got) else got      # the hint itself read back: not speech

    async def _words(self) -> str:
        got = await asyncio.gather(*self.pieces, return_exceptions=True)
        return heal_spacing(" ".join(x for x in got if isinstance(x, str) and x).strip(), self.vocab)

    def _interjection_streak(self) -> int:
        """How many of the latest answers, counted backwards without a break, ended in an interruption."""
        n = 0
        for t in reversed(self.turns):
            if not t.get("interrupted"): break
            n += 1
        return n

    async def _partial(self):
        """What has been said so far: used for the interruption rules and to prepare a follow-up before the answer ends."""
        pieces, cut = list(self.pieces), self.cut; t0 = self.answer_t0
        tail = bytes(self.buf[cut:])
        try:
            done = " ".join(x for x in await asyncio.gather(*pieces, return_exceptions=True) if isinstance(x, str) and x)
            extra = await self._hear(tail) if len(tail) > IN_RATE and rms(tail) >= VOICED_RMS / 2 else ""
        except Exception: return
        text = heal_spacing(f"{done} {extra}".strip(), self.vocab)
        if self.state != "listening" or t0 != self.answer_t0 or not text: return
        self.heard = text
        await self._event({"type": "USER_SPEAKING", "partial": text})
        if self.warm_on: return                                           # no follow-up or interruption in the practice questions
        self.e.speculate_followup(text)
        if self._interjection_streak() >= MAX_IJ_STREAK: return              # two interruptions in a row are enough: let this answer be given
        d = await self.e.should_interject(text, time.monotonic() - t0)
        if not d.interject or self.state != "listening" or t0 != self.answer_t0: return
        q = await self.e.make_interjection(d.kind, text, d.reason)
        if not q or self.state != "listening" or t0 != self.answer_t0: return
        self.state = "asking"; act = INTERJECTION_ACTION.get(d.kind, Action.CLARIFY)
        asked = self.e.cur.text if self.e.cur else ""; meta_now = self._meta()
        self.e.accept_interjection(q, text, synthetic_assessment(d), act)
        self.turns.append({"question": asked, "answer": text, "interrupted": d.kind, "next": q, **meta_now}); self.open_answer = False
        self.evaluator = self._interrupter(d.kind, f"{d.reason} {q}")          # anyone may cut in; the one who knows the field does for a wrong figure
        await self._event({"type": "AGENT_INTERJECTED", "kind": d.kind, "reason": d.reason})
        await self._event({"type": "AGENT_THINKING"})
        await self.ask(q, interjection=True)

    # ---------- the button ----------
    async def _finish(self, pressed: float):
        for name in ("spec_task", "fu_task"):                          # a follow-up still being written is dropped: no model is waited for after the button
            t = getattr(self.e, name, None)
            if t is not None and not t.done(): t.cancel()
        tail = bytes(self.buf[self.cut:])
        self._cut_tail(tail)
        await self._event({"type": "AGENT_THINKING"})
        failed = [x for x in await asyncio.gather(*self.pieces, return_exceptions=True) if isinstance(x, BaseException)]
        text = await self._words(); heard_at = time.monotonic()
        if self.carry: text = f"{self.carry} {text}".strip(); self.carry = ""              # what was said before the silence note belongs to this answer
        if self.warm_on: return await self._finish_warm(text, failed, pressed)
        answered_q = self.e.cur; current = answered_q.text; meta_now = self._meta()
        if self.state != "deciding": return                            # the practice ended meanwhile: keep_unfinished records the answer
        if not text:                                                   # nothing heard (or speech-to-text failed)
            self.open_answer = False; self.unheard += 1
            moved = None
            if self.unheard == 2:                                       # twice in a row: not the same question a third time
                self.e.answers.append(""); moved = self.e._pop_fresh()
                if moved is not None: self.e._asked(moved)
            level = loudness(bytes(self.buf)); why = why_unheard(bool(failed), meta_now["seconds"], level)
            self.turns.append({"question": current, "answer": "", "stt_failed": bool(failed), "pressed": pressed, "next": moved.text if moved else current, "unheard": why, "level": round(level), **meta_now})
            if self.unheard >= UNHEARD_LIMIT:
                await self._event({"type": "ERROR", "message": "받아쓰기가 계속 실패해요. 잠시 뒤 다시 시작해 주세요" if failed else f"{why} 세 번 연속 답변을 듣지 못했어요. 사용 중인 마이크를 확인한 뒤 다시 시작해 주세요"}); self.state = "closed"; return
            if moved is not None: await self.ask(moved.text, note=f"{why} 우선 다음 질문으로 넘어갈게요."); return
            await self.ask(current, repeat=True, note=f"{why} 다시 여쭙겠습니다."); return
        self.unheard = 0
        await self._event({"type": "ANSWER_COMPLETED", "text": text})
        a = self.e.fast_assess(text); v = self.e.quick_verdict(text, current)
        question = ""; action = None
        async for action, token in self.e.plan_and_stream(text, a, forced_action=self.e.next_action(v, a), verdict=v): question += token
        if self.state != "deciding": return
        question = question.strip(); self.open_answer = False
        clarify = getattr(self.e, "last_clarify", None); self.e.last_clarify = None
        repeat = bool(clarify) or action == Action.REPEAT
        followup = not repeat and action in FOLLOW and getattr(self.e.cur, "source", "") not in ("live", "user")
        if not question: question = current; repeat = True
        meta = None if followup or repeat else question_meta(self.e.cur)
        kind = kind_for(text, Action.REPEAT if repeat else action, self.e._dont_know(text), self.e.judged(answered_q, text), self.reacted)
        said_first = self.reactions.peek(kind) if kind else ""
        if said_first and not self._ready_audio(said_first): said_first = ""
        self.reacted = bool(said_first)
        if said_first: self.reactions.used(said_first)
        self.turns.append({"question": current, "answer": text, "verdict": v.get("verdict"), "next": question, "followup": followup, "next_meta": meta,
                           "reaction": said_first or None, "gap": getattr(self.e.cur, "gap", "") or None, "gap_quote": getattr(self.e.cur, "gap_quote", "") or None,
                           "stt_failed": bool(failed), "pressed": pressed, "stt_s": round(heard_at - pressed, 3), "decide_s": round(time.monotonic() - heard_at, 3), **meta_now})
        note = {"repeat": "네, 다시 말씀드릴게요.", "easier": "질문은 그대로 다시 말씀드릴게요."}.get(clarify, "")
        await self.ask(question, followup=followup, repeat=repeat, note=note, before=said_first)

    def _cut_tail(self, tail: bytes):
        if len(tail) >= int(0.3 * IN_RATE) * 2 and rms(tail) >= VOICED_RMS / 2: self.pieces.append(self._bg(self._hear(tail)))
        self.cut = len(self.buf)                                       # sent once: never transcribed a second time

    async def keep_unfinished(self, limit: float = END_STT_S):
        """The practice ends (time is up, the screen left) while an answer is open: record what was said. No next question is made.
        `unfinished` is True when the person had not pressed the button yet."""
        if self.warm_on or not self.open_answer or self.state not in ("listening", "deciding"): return          # a practice answer is never kept
        speaking_still = self.state == "listening"; self.state = "ending"; self.open_answer = False
        if speaking_still: self._cut_tail(bytes(self.buf[self.cut:]))
        if not self.pieces: return
        done, late = await asyncio.wait(self.pieces, timeout=limit)
        heard = [p.result() for p in self.pieces if p in done and not p.cancelled() and not p.exception()]
        text = heal_spacing(" ".join(x for x in heard if x).strip(), self.vocab)
        missing = bool(late) or len(heard) < len(self.pieces)
        if text or missing:
            self.turns.append({"question": self.e.cur.text, "answer": text, "unfinished": speaking_still, "stt_failed": missing, "next": "", **self._meta()})

    def report(self) -> list[dict]:
        return [{k: v for k, v in t.items() if k != "pressed"} for t in self.turns]

    async def close(self):
        self.state = "closed"; self.e.stop_prefetch()
        for t in [*self.tasks, getattr(self.e, "spec_task", None), getattr(self.e, "fu_task", None)]:
            if t is not None and not t.done(): t.cancel()
