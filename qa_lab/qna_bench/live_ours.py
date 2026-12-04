"""Test harness for the product's live question generation (core/live_questions.py): the same code as the app, with cached and
recorded OpenAI calls, and the talk arriving at speaking speed. No answer key is read here."""
from __future__ import annotations
import argparse, asyncio, json, pathlib, re, time
import qa_lab                                                   # noqa: F401
from . import cloud as cloud_mod
from .cloud import OpenAIBackend
from .common import Meter
from ..core.importance import split_materials, criteria
from .live import chunk_schedule, LockedSpend, STT_DELAY
from ..core.extract import extract
from ..core.live_questions import *                              # noqa: F401,F403
from ..core.live_questions import LiveQuestions, CORRECTION_SAID, may_close, RfpView, compliance, verify_wrong_points, order, TARGETS

cloud_mod.MAX_OUT = 4000                                        # several questions with quotes per call

def load(root: pathlib.Path, rfp: str, proposal: str, talk: str) -> tuple[str, str, str]:
    r, p, t = (extract(n, (root / n).read_bytes()).text for n in (rfp, proposal, talk))
    t = "\n".join(re.sub(r"\[[^\]]*\]", "", l).strip() for l in t.split("\n"))              # stage marks such as [슬라이드 2] are not speech
    return r, p, re.sub(r"\n{2,}", "\n", t).strip()

MATERIALS_DELAY = 1.0

def caller(meter: Meter):
    async def ask(system: str, user: str) -> dict: return await asyncio.to_thread(meter.json, system, user)
    return ask

async def run_model(model: str, rfp: str, proposal: str, talk: str, crit, backend, speed: float = 1.0, core_text: str = "", checker_model: str = "gpt-6.1-terra", materials=None) -> dict:
    meter = Meter(model, cloud=backend)
    checker = Meter(checker_model, cloud=OpenAIBackend(checker_model, backend.spend, backend.cache.parent / f"cache_check_{model}_{checker_model}"))
    q = LiveQuestions(rfp, proposal, caller(meter), caller(checker), crit=crit, core_text=core_text, log=lambda m: print(f"[{model}] {m}", flush=True))
    await q.prepare()
    chunks = chunk_schedule(talk); total = chunks[-1]["end"]; t0 = time.monotonic()
    for c in chunks:
        arrive = c["end"] + STT_DELAY
        await asyncio.sleep(max(0.0, arrive / speed - (time.monotonic() - t0))); began = time.monotonic() - t0
        await q.feed(c["sentences"])
        q.rows[-1].update(spoken_to=c["end"], queued_s=round(max(0.0, began - arrive), 2), after_speech_s=round(time.monotonic() - t0 - c["end"], 2))
    await asyncio.sleep(max(0.0, total / speed - (time.monotonic() - t0)))
    at_end = len(q.pool.live()); askable_end = len(q.askable()); ended = time.monotonic(); n_rows = len(q.rows)
    q.on_change = lambda: [r.setdefault("after_end_s", round(time.monotonic() - ended, 2)) for r in q.rows[n_rows:]]
    early = {}
    async def materials_later():                          # the team's analysis rows arrive about 1 s after the talk ends
        await asyncio.sleep(MATERIALS_DELAY / speed); await q.add_materials(materials)
        early.update(materials_ready_s=round(time.monotonic() - ended, 1), askable_then=len(q.askable()))
    await asyncio.gather(q.finish(talk), *([materials_later()] if materials else []))
    return {"model": model, "checker": checker_model, "talk_s": total, "chunks": len(chunks), "live_at_talk_end": at_end, "all_ready_after_end_s": round(time.monotonic() - ended, 1), "rows": q.rows, "ordered": q.ordered(), "all": list(q.pool.q.values()),
            "updates": q.pool.log, "rejected": q.pool.rejected, "materials": q.material_log, "errors": q.errors, **early, "askable_at_talk_end": askable_end, "calls": meter.calls + checker.calls, "usd": round(meter.usd + checker.usd, 5)}

async def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--rfp", required=True); ap.add_argument("--proposal", required=True); ap.add_argument("--talk", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--budget", type=float, default=3.0); ap.add_argument("--core", default=""); ap.add_argument("--models", default="gpt-6-luna,gpt-6.1-terra"); ap.add_argument("--speed", type=float, default=1.0); ap.add_argument("--spend", default="data/qna_benchmark/spend.json"); ap.add_argument("--checker", default="gpt-6.1-terra", help="same = the generating model"); ap.add_argument("--materials", default="", help="analysis report or qa_materials JSON")
    a = ap.parse_args(argv)
    rfp, proposal, talk = load(pathlib.Path(a.root), a.rfp, a.proposal, a.talk)
    crit = criteria(split_materials(f"[RFP: r]\n{rfp}")); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print("criteria", crit, flush=True)
    spend = LockedSpend(pathlib.Path(a.spend), a.budget)
    core = (pathlib.Path(a.root) / a.core).read_text() if a.core else ""
    res = await asyncio.gather(*[run_model(m, rfp, proposal, talk, crit, OpenAIBackend(m, spend, out / f"cache_{m}"), a.speed, core, m if a.checker == "same" else a.checker, (pathlib.Path(a.materials).read_text() if a.materials else None)) for m in a.models.split(",")])
    (out / "questions.json").write_text(json.dumps({"criteria": crit, "runs": res}, ensure_ascii=False, indent=1))
    print(f"total recorded spend ${spend.d['usd']:.4f}", flush=True)

if __name__ == "__main__": asyncio.run(main())
