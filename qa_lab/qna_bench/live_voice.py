"""Experiment: the product's own VoiceRuntime (button mode). Synthetic answer audio is fed at real speed (real Silero VAD, Whisper, rules,
follow-up speculation, interjection and Supertonic voice), then 'answer done' is pressed. Times are read from the runtime itself.
The speaker is a synthetic voice and the last step (loudspeaker playback in a browser) is not included."""
from __future__ import annotations
import argparse, asyncio, json, pathlib, re, time, numpy as np
import qa_lab                                                   # noqa: F401
from .live_ours import load
from ..cases.case_b import build
from ..contracts import Action, Question, EventType
from ..core.passage import apply_passage, stt_terms
from ..core.question_queue import QuestionQueue
from ..providers.tts import SupertonicTTS

SR = 16000
CASES_FILE = pathlib.Path("data/qna_benchmark/live_voice_cases.json")     # sample-project sentences: kept in the git-ignored folder  # id, kind, what should happen, question, answer
def load_cases() -> list:
    return [tuple(c) for c in json.loads(CASES_FILE.read_text())]

def synth_answer(voice: SupertonicTTS, text: str) -> np.ndarray:
    parts = []
    for s in [x for x in re.split(r"(?<=[.?!])\s+", text) if x]:
        parts += [voice._synth(s), np.zeros(int(0.9 * SR), np.float32)]             # a natural pause after each sentence
    return np.concatenate(parts[:-1]).astype(np.float32)

async def run_case(case, model: str, make_engine, make_runtime, passage: str, pool: list[dict], voice) -> dict:
    cid, kind, expect, question, answer = case
    audio = synth_answer(voice, answer)
    eng = make_engine(); eng.keep_going = True
    events: list[tuple[float, str, dict]] = []; said: list[tuple[float, str]] = []
    rt = make_runtime(eng, lambda ev: events.append((time.monotonic(), ev.type.value if hasattr(ev.type, "value") else str(ev.type), dict(ev.data))), lambda pcm, m: said.append((time.monotonic(), m.get("text", ""))))
    await apply_passage(eng, passage)
    eng.queue = QuestionQueue(); eng._bank = {"qs": [], "done": True, "exhausted": True, "llm": None}; eng._bank_i = 0           # the prepared questions are the ones made during the talk
    prepared = [q for q in pool if q["question"] != question][:6]
    for i, q in enumerate(prepared): eng.queue.add(Question(q["question"], Action.SWITCH, None, 0.9 - i * 0.01, "bank", ""))
    rt.stt.prompt = stt_terms(passage) or None
    rt.start_audio_prewarm()
    cur = Question(question, Action.DEEPEN, None, 1.0, "passage", "", status="asked"); eng.cur = cur; eng.asked_texts.append(question)
    await rt.speak_text(question)
    if rt.agent_task: await rt.agent_task
    await asyncio.sleep(9.0)                                                    # the prepared questions get their voice meanwhile
    events.clear(); said.clear()
    feed = np.concatenate([audio, np.zeros(int(0.3 * SR), np.float32)]); step = 512; t0 = time.monotonic(); cut_at = None
    for i in range(0, len(feed), step):
        await asyncio.sleep(max(0.0, i / SR - (time.monotonic() - t0)))
        await rt.feed(feed[i:i + step])
        if any(e[1] == "AGENT_INTERJECTED" for e in events):                    # the person stops to listen
            cut_at = time.monotonic() - t0; break
    out = {"case": cid, "kind": kind, "expect": expect, "model": model, "question": question, "answer_s": round(len(audio) / SR, 1), "prepared_waiting": len(prepared)}
    ij = next((e for e in events if e[1] == "AGENT_INTERJECTED"), None)
    if ij:
        for _ in range(200):
            if any(e[1] == "QUESTION_STARTED" for e in events): break
            await asyncio.sleep(0.05)
        qs = next((e for e in events if e[1] == "QUESTION_STARTED"), None); a0 = next((t for t, _ in said if t >= ij[0]), None)
        out.update(interjected=True, interject_at_s=round(ij[0] - t0, 1), interject_kind=ij[2].get("kind"), interject_reason=str(ij[2].get("reason"))[:120],
                   interject_question=(qs[2].get("text") if qs else None), interject_audio_after_decision_s=None if a0 is None else round(a0 - ij[0], 2))
    else:
        press = time.monotonic(); ok, why = await rt.finish_answer()
        for _ in range(600):
            if any(e[1] == "QUESTION_STARTED" for e in events): break
            await asyncio.sleep(0.05)
        qs = next((e for e in events if e[1] == "QUESTION_STARTED"), None); lat = next((e[2] for e in events if e[1] == "LATENCY"), {})
        after = [(t, x) for t, x in said if t >= press]
        first = after[0][0] - press if after else None
        qa = next((t - press for t, x in after if "?" in x or "？" in x), None)
        resp = rt.responses[-1] if rt.responses else {}
        out.update(interjected=False, pressed=ok, why=why, first_sound_s=None if first is None else round(first, 2), question_sound_s=None if qa is None else round(qa, 2),
                   first_sound_text=after[0][1][:60] if after else "", stage=lat, heard=resp.get("stt_text", ""), next_question=(qs[2].get("text") if qs else None),
                   is_followup=bool(resp.get("is_fu")), fu_type=resp.get("fu_type"), fu_note=resp.get("fu_note"), action=resp.get("action"),
                   rule_contradictions=(resp.get("assessment") or {}).get("contradictions"))
    eng.stop_prefetch()
    for name in ("_audio_task", "_refill_task", "bg", "agent_task", "partial_task", "_spec_audio"):
        t = getattr(rt, name, None)
        if t is not None and not t.done(): t.cancel()
    return out

async def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--rfp", required=True); ap.add_argument("--proposal", required=True); ap.add_argument("--talk", required=True)
    ap.add_argument("--run", required=True); ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    rfp, proposal, _ = load(pathlib.Path(a.root), a.rfp, a.proposal, a.talk); passage = rfp + "\n\n" + proposal
    runs = {r["model"]: r for r in json.loads((pathlib.Path(a.run) / "questions.json").read_text())["runs"]}
    voice = SupertonicTTS("M1"); voice.warm(); rows = []; out = pathlib.Path(a.run) / f"voice_{a.only.replace(',', '') or 'all'}.json"
    for model in ("gpt-6-luna", "gpt-6.1-terra"):
        make_engine, make_runtime, info = build({"llm": f"openai:{model}", "stt": "small", "tts": "supertonic:F1", "strategy": "two_track", "interjection": "rule", "turn_mode": "manual"})
        for case in load_cases():
            if a.only and case[0] not in a.only.split(","): continue
            if case[0].startswith("I") and model != "gpt-6-luna": continue      # interruptions are rules and fixed sentences: the model plays no part
            try: r = await run_case(case, model, make_engine, make_runtime, passage, runs[model]["ordered"], voice)
            except Exception as ex: r = {"case": case[0], "model": model, "error": repr(ex)[:300]}
            rows.append(r); out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
            print(f"[V {model[4:]}] {r['case']} answer={r.get('answer_s')}s interjected={r.get('interjected')} {r.get('interject_kind', '')} first={r.get('first_sound_s')} q={r.get('question_sound_s')} {r.get('error', '')}", flush=True)
            await asyncio.sleep(3)

if __name__ == "__main__": asyncio.run(main())
