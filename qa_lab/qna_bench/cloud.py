"""OpenAI backend with a result cache (identical request = no second charge) and a hard spending cap.
The cap counts ACTUAL billed tokens from the API; before each new call the worst case of that call must still fit. The key is never printed."""
from __future__ import annotations
import hashlib, json, os, pathlib, time, httpx

PRICE = {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.00, 5.00), "gpt-6.2-sol": (2.00, 10.00)}     # USD per 1M tokens (recorded 2026-11-19)
URL = "https://api.openai.com/v1/chat/completions"
MAX_OUT = 2000            # visible + reasoning tokens per call

class BudgetExceeded(RuntimeError): pass

class Spend:
    """Cumulative spend across runs, in one file next to the results."""
    def __init__(self, path: pathlib.Path, cap: float):
        self.path = path; self.cap = cap
        self.d = json.loads(path.read_text()) if path.exists() else {"usd": 0.0, "calls": 0, "by_model": {}}
    def check(self, model: str, prompt_chars: int):
        pi, po = PRICE[model]; worst = (prompt_chars * 1.4 * pi + MAX_OUT * po) / 1e6      # 1.4 tokens per char is above anything Korean text needs
        if self.d["usd"] + self.d.get("unconfirmed_usd", 0.0) + worst > self.cap: raise BudgetExceeded(f"cap ${self.cap}: spent ${self.d['usd']:.4f}, next call could cost ${worst:.4f}")
    def unconfirmed(self, model: str, prompt_chars: int):
        """A request that was sent but got no answer may still be billed: count a typical cost for it against the cap."""
        pi, po = PRICE[model]; self.d["unconfirmed_usd"] = self.d.get("unconfirmed_usd", 0.0) + (prompt_chars * 0.8 * pi + 800 * po) / 1e6
        self.d["unconfirmed_calls"] = self.d.get("unconfirmed_calls", 0) + 1; self._save()
    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True); tmp = self.path.with_suffix(".tmp"); tmp.write_text(json.dumps(self.d, indent=1)); tmp.replace(self.path)
    def add(self, model: str, prompt: int, out: int) -> float:
        pi, po = PRICE[model]; usd = (prompt * pi + out * po) / 1e6
        self.d["usd"] += usd; self.d["calls"] += 1; m = self.d["by_model"].setdefault(model, {"usd": 0.0, "calls": 0}); m["usd"] += usd; m["calls"] += 1
        self._save()
        return usd

class OpenAIBackend:
    efforts = ({"reasoning_effort": "minimal"}, {"reasoning_effort": "low"}, {})        # the lowest setting the model accepts (a rejected request is not billed)
    def __init__(self, model: str, spend: Spend, cache_dir: pathlib.Path, post=None):
        if model not in PRICE: raise ValueError(f"no price recorded for {model}: refusing to spend")
        self.model = model; self.spend = spend; self.cache = cache_dir; self._effort = None
        self._post = post or self._http
    def _http(self, body: dict):
        key = os.environ.get("OPENAI_API_KEY")
        if not key: raise RuntimeError("OPENAI_API_KEY is not set (ai/qa-lab/.env)")
        r = httpx.post(URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=httpx.Timeout(60.0, connect=15.0))
        return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else {})
    def call(self, system: str, user: str) -> dict:
        """-> {"text", "prompt_tokens", "output_tokens", "seconds", "usd", "cached"}"""
        h = hashlib.sha256(f"{self.model}\x00{system}\x00{user}".encode()).hexdigest()[:32]; f = self.cache / f"{h}.json"
        if f.exists(): return {**json.loads(f.read_text()), "usd": 0.0, "cached": True}
        self.spend.check(self.model, len(system) + len(user))
        base = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}, "max_completion_tokens": MAX_OUT}
        for attempt in range(3):
            for eff in ([self._effort] if self._effort is not None else self.efforts):
                t0 = time.monotonic()
                try: status, d = self._post({**base, **eff})
                except httpx.HTTPError as ex:                 # dropped connection / timeout: retried below; counted as possibly billed
                    self.spend.unconfirmed(self.model, len(system) + len(user)); status, d = 599, {"error": {"message": type(ex).__name__}}
                    self.spend.check(self.model, len(system) + len(user))
                if status == 400 and "reasoning" in json.dumps(d): continue
                break
            if status == 200: break
            if status in (429, 500, 502, 503, 599) and attempt < 2: time.sleep(3 * (attempt + 1)); continue
            raise RuntimeError(f"openai HTTP {status}: {str(d.get('error', {}).get('message', ''))[:200]}")
        self._effort = eff; u = d.get("usage", {}); p, o = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        usd = self.spend.add(self.model, p, o)
        res = {"text": d["choices"][0]["message"].get("content") or "", "prompt_tokens": p, "output_tokens": o, "seconds": round(time.monotonic() - t0, 2)}
        self.cache.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(res, ensure_ascii=False))
        return {**res, "usd": usd, "cached": False}
