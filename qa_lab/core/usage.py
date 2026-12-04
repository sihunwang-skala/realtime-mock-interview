"""OpenAI token use of the app, appended locally (git-ignored data/) so the real cost can be seen. Never stores prompts or answers."""
from __future__ import annotations
import fcntl, json, os, pathlib, threading

PATH = pathlib.Path(os.environ.get("QA_USAGE_FILE") or pathlib.Path(__file__).resolve().parents[2] / "data" / "openai_usage.json")
PRICE = {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.00, 5.00), "gpt-6.2-sol": (2.00, 10.00)}     # USD per 1M tokens (recorded 2026-11-19)
_LOCK = threading.Lock()

def record(model: str, usage, what: str):
    if usage is None: return
    p, o = getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0
    try:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, open(PATH.with_suffix(".lock"), "w") as lock:          # more than one process may record (app + tests)
            fcntl.flock(lock, fcntl.LOCK_EX)
            d = json.loads(PATH.read_text()) if PATH.exists() else {}
            m = d.setdefault(f"{model} · {what}", {"calls": 0, "prompt_tokens": 0, "output_tokens": 0, "usd": 0.0})
            pi, po = PRICE.get(model, (0.0, 0.0)); m["calls"] += 1; m["prompt_tokens"] += p; m["output_tokens"] += o; m["usd"] = round(m["usd"] + (p * pi + o * po) / 1e6, 6)
            tmp = PATH.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1)); tmp.replace(PATH)
    except Exception: pass                                 # bookkeeping never breaks a session
