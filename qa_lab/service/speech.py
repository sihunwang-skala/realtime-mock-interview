"""Speech in and out for the service, behind two small interfaces so the place they run can change.
  transcribe(pcm16 16 kHz mono bytes) -> str        stream(text) -> PCM16 24 kHz mono bytes, piece by piece
QA_STT=openai (default) | gpu (the team's Whisper GPU service)      QA_TTS=openai
No local model: the service image has none. Audio and text sent to these providers are never written to disk or logged."""
from __future__ import annotations
import array, asyncio, os, re, shutil
import httpx
from ..core.evaluators import speed_of_voice

IN_RATE, OUT_RATE = 16000, 24000
HALLUCINATION = re.compile(r"^\W*(시청해 ?주셔서 ?감사합니다|구독과 ?좋아요.*|감사합니다\W*감사합니다.*|MBC ?뉴스.*|자막 ?제공.*)\W*$")

def clean(text: str) -> str:
    """Speech-to-text models invent stock phrases for noise: those are dropped."""
    t = " ".join((text or "").split())
    return "" if HALLUCINATION.match(t) else t

def wav_bytes(pcm: bytes, rate: int = IN_RATE) -> bytes:
    import io, wave
    b = io.BytesIO()
    with wave.open(b, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
    return b.getvalue()

class OpenAISTT:
    def __init__(self, model: str | None = None):
        from openai import AsyncOpenAI
        self.model = model or os.environ.get("QA_STT_MODEL") or "gpt-transcribe"; self.name = f"openai:{self.model}"
        self.c = AsyncOpenAI(timeout=15.0, max_retries=1)
    async def transcribe(self, pcm: bytes, hint: str = "") -> str:
        r = await self.c.audio.transcriptions.create(model=self.model, file=("a.wav", wav_bytes(pcm), "audio/wav"), language="ko", **({"prompt": hint} if hint else {}))
        return clean(r.text)

class TeamGpuSTT:
    """ai/analysis-engine/whisper_server.py (in-cluster only): float32 samples as a file, words back. 503 = the GPU is busy."""
    def __init__(self, url: str | None = None, model: str | None = None, client: httpx.AsyncClient | None = None):
        self.url = (url or os.environ.get("QA_STT_URL") or "").rstrip("/"); self.model = model or os.environ.get("QA_STT_MODEL") or ""
        if not self.url or not self.model: raise RuntimeError("QA_STT=gpu에는 QA_STT_URL과 QA_STT_MODEL(GPU 서비스의 STT_MODEL)이 필요해요")
        self.name = f"gpu:{self.model}"; self.c = client or httpx.AsyncClient(timeout=15.0)
    async def transcribe(self, pcm: bytes, hint: str = "") -> str:
        import asyncio, sys
        ints = array.array("h"); ints.frombytes(pcm[: len(pcm) // 2 * 2])
        floats = array.array("f", (x / 32768.0 for x in ints))
        if sys.byteorder == "big": floats.byteswap()
        for attempt in range(4):
            r = await self.c.post(self.url + "/transcribe", files={"audio": ("a.f32", floats.tobytes(), "application/octet-stream")}, data={"model_name": self.model, "offset": "0", "prompt": hint})
            if r.status_code != 503: break
            await asyncio.sleep(0.25 * (attempt + 1))                      # shared GPU: the presentation analysis may be using it
        r.raise_for_status()
        return clean("".join(str(w.get("word", "")) if str(w.get("word", "")).startswith(" ") else " " + str(w.get("word", "")) for w in r.json().get("words", [])))

_NATIVE_ONES = {1: "한", 2: "두", 3: "세", 4: "네", 5: "다섯", 6: "여섯", 7: "일곱", 8: "여덟", 9: "아홉"}
_NATIVE_TENS = {1: "열", 2: "스물", 3: "서른", 4: "마흔", 5: "쉰", 6: "예순", 7: "일흔", 8: "여든", 9: "아흔"}
_NATIVE_TEN_ALONE = {2: "스무"}
_COUNTER = re.compile(r"(?<![\d.,])(\d{1,2})\s?(시간|명|개(?!월)|가지|곳|건|대|마리|권|장)")

def _native(n: int) -> str | None:
    """1~99 as the native Korean count word before a counter (4 -> 네, 12 -> 열두, 20 -> 스무). None when it is not a plain count."""
    if not 1 <= n <= 99: return None
    tens, ones = divmod(n, 10)
    if ones == 0: return _NATIVE_TEN_ALONE.get(tens, _NATIVE_TENS[tens])
    return (_NATIVE_TENS[tens] if tens else "") + _NATIVE_ONES[ones]

def _spoken(text: str) -> str:
    """What the voice is given: counts before 시간·명·개… in native Korean words ("4시간" -> "네 시간", read in Sino-Korean they sound foreign)."""
    t = _COUNTER.sub(lambda m: f"{_native(int(m.group(1))) or m.group(1)} {m.group(2)}", text)
    return t.replace("%p", "퍼센트포인트").replace("%", "퍼센트").replace("~", "에서 ")

async def stretch(pieces, speed: float):
    """PCM16 24 kHz in, the same format out, played `speed` times faster with the pitch kept; works while the audio is still arriving.
    Without ffmpeg the audio goes through unchanged: a question at normal speed is better than no question."""
    exe = shutil.which("ffmpeg")
    if abs(speed - 1.0) < 0.005 or not exe:
        async for x in pieces: yield x
        return
    fmt = ["-f", "s16le", "-ar", "24000", "-ac", "1"]
    proc = await asyncio.create_subprocess_exec(exe, "-loglevel", "error", "-fflags", "nobuffer", "-probesize", "32", "-analyzeduration", "0", *fmt, "-i", "pipe:0",
                                                "-filter:a", f"atempo={speed:.2f}", *fmt, "-flush_packets", "1", "pipe:1", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    async def feed():
        try:
            async for x in pieces:
                proc.stdin.write(x); await proc.stdin.drain()
        finally: proc.stdin.close()
    feeder = asyncio.create_task(feed()); carry = b""
    try:
        while chunk := await proc.stdout.read(4800):
            carry += chunk; n = len(carry) // 2 * 2
            if n: yield carry[:n]; carry = carry[n:]
        await feeder                                    # a failed voice request must fail here too, not end quietly
    finally:
        if not feeder.done(): feeder.cancel()
        if proc.returncode is None:
            try: proc.kill()
            except ProcessLookupError: pass
        await proc.wait()

class OpenAITTS:
    def __init__(self, voice: str | None = None, model: str = "gpt-4o-mini-tts"):
        self.voice = voice or os.environ.get("QA_TTS_VOICE") or "marin"; self.model = model; self.name = f"openai-tts:{self.voice}"
        self.c = httpx.AsyncClient(timeout=30.0)
    async def stream(self, text: str, voice: str | None = None):
        """voice: the asking evaluator's, at that evaluator's speed; QA_TTS_VOICE (or marin) at normal speed when none is given."""
        async for piece in stretch(self._raw(text, voice), speed_of_voice(voice)): yield piece

    async def _raw(self, text: str, voice: str | None):
        body = {"model": self.model, "voice": voice or self.voice, "input": _spoken(text), "response_format": "pcm",
                "instructions": "차분하고 친절한 한국어 평가위원처럼, 사람이 대화하듯 또박또박 말한다."}
        async with self.c.stream("POST", "https://api.openai.com/v1/audio/speech", json=body, headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}) as r:
            if r.status_code != 200:
                await r.aread(); raise RuntimeError(f"tts HTTP {r.status_code}")
            carry = b""
            async for piece in r.aiter_bytes(4800):
                carry += piece; n = len(carry) // 2 * 2
                if n: yield carry[:n]; carry = carry[n:]

_SHARED: dict = {}
def default_speech():
    """One pair for the whole process (connections are reused)."""
    if not _SHARED:
        _SHARED["stt"] = TeamGpuSTT() if os.environ.get("QA_STT") == "gpu" else OpenAISTT()
        _SHARED["tts"] = OpenAITTS()
    return _SHARED["stt"], _SHARED["tts"]
