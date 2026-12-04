"""Run one system over every transcript, each as an independent session. Writes raw findings and the ranked question queue.
  python -m qa_lab.qna_bench.run --dataset data/qna_benchmark --system rag --mode batch --model qwen2.5:7b --tag baseline"""
from __future__ import annotations
import argparse, json, pathlib, time, subprocess
from .common import Meter, dedup_and_rank, to_dicts
from .cloud import OpenAIBackend, Spend, BudgetExceeded
from .data import Dataset
from .systems import SYSTEMS

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--system", required=True, choices=list(SYSTEMS))
    ap.add_argument("--mode", choices=["batch", "stream"], default="batch"); ap.add_argument("--model", default="qwen2.5:7b"); ap.add_argument("--tag", default="baseline"); ap.add_argument("--only", nargs="*")
    ap.add_argument("--budget", type=float, default=3.0, help="hard cap in USD across all cloud runs of this dataset")
    a = ap.parse_args(); ds = Dataset(a.dataset)
    out = pathlib.Path(a.dataset) / "runs" / a.tag / f"{a.system}_{a.mode}_{a.model.replace(':', '-')}"; out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    for name, transcript in ds.transcripts.items():
        if a.only and name not in a.only: continue
        cloud = None
        if a.model.startswith("openai:"):
            root = pathlib.Path(a.dataset); spend = Spend(root / "spend.json", a.budget); cloud = OpenAIBackend(a.model.split(":", 1)[1], spend, root / "cache")
        m = Meter(a.model, cloud=cloud); t0 = time.monotonic()
        try: raw, extra = SYSTEMS[a.system](ds, name, transcript, m, stream=(a.mode == "stream"))
        except BudgetExceeded as ex: print("STOPPED:", ex); return 2
        ranked = dedup_and_rank(raw)
        rec = {"session": name, "system": a.system, "mode": a.mode, "model": a.model, "git": commit, "seconds": round(time.monotonic() - t0, 2),
               "llm_calls": m.calls, "llm_errors": m.errors, "prompt_tokens": m.prompt_tokens, "output_tokens": m.out_tokens, "usd": round(m.usd, 6), "usd_without_reuse": round(m.usd_logical, 6), "cached_calls": m.cached_calls, "llm_seconds": round(m.llm_s, 2), "extra": extra,
               "candidates": to_dicts(raw), "questions": to_dicts(ranked)}
        (out / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        total = json.loads((pathlib.Path(a.dataset) / "spend.json").read_text())["usd"] if cloud else 0.0
        print(f"{a.system:11} {a.mode:6} {name}: {len(raw):3} candidates -> {len(ranked):3} questions, {m.calls} calls ({m.cached_calls} reused), {rec['llm_seconds']}s, ${m.usd:.4f} (total ${total:.4f})", flush=True)
if __name__ == "__main__": raise SystemExit(main() or 0)
