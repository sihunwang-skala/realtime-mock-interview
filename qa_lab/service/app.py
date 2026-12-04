"""The app that is deployed:  uvicorn qa_lab.service.app:app --host 0.0.0.0 --port 8080   (exactly one worker: talks live in memory)."""
from __future__ import annotations
import asyncio, json, os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from .auth import token_ok, require_configured
from .talks import TalkStore

MAX_BODY = 2_000_000

def _default_speech():
    from .speech import default_speech
    return default_speech()

async def _guard(coro, fail, talk_id):
    try: await coro
    except asyncio.CancelledError: raise
    except Exception as ex:
        print(f"[voice {talk_id}] {type(ex).__name__}", flush=True); await fail("질의응답을 이어가지 못했어요")

AUTH_WAIT_S = 10.0
IDLE_S = 10 * 60           # nothing at all from the screen for this long: the practice is over
MAX_FRAME = 64_000         # 2 s of 16 kHz PCM16

def create_app(store: TalkStore | None = None, speech=None, engine_llm=None) -> FastAPI:
    """speech: () -> (stt, tts); engine_llm: talk -> LLM. Tests pass fakes; the defaults call the configured providers."""
    talks = store or TalkStore()
    @asynccontextmanager
    async def lifespan(app):
        require_configured()
        yield
        for t in list(talks.talks.values()): t.close()
    app = FastAPI(title="qa-service", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.talks = talks

    def reply(result): return JSONResponse(result[1], status_code=result[0])
    def refused(): return JSONResponse({"ok": False, "code": "unauthorized", "error": "X-QA-Token이 없거나 달라요"}, status_code=401)

    async def read(request: Request):
        """-> (body, None) or (None, response). The token is checked before the body is read."""
        if not token_ok(request.headers): return None, refused()
        raw = bytearray()
        async for piece in request.stream():
            raw += piece
            if len(raw) > MAX_BODY: return None, JSONResponse({"ok": False, "code": "too_long", "error": "요청이 너무 커요"}, status_code=413)
        try: body = json.loads(raw)
        except Exception: body = None
        if not isinstance(body, dict): return None, JSONResponse({"ok": False, "code": "bad_json", "error": "JSON 객체를 보내 주세요"}, status_code=400)
        return body, None

    def post(path: str, op):
        async def handler(request: Request):
            body, no = await read(request)
            return no or reply(op(body))
        app.add_api_route(path, handler, methods=["POST"], name=path)
    post("/api/talk/start", talks.start); post("/api/talk/chunk", talks.chunk); post("/api/talk/end", talks.end); post("/api/qa_materials", talks.materials); post("/api/talk/delivery", talks.delivery)

    @app.get("/api/live_questions")
    async def questions(request: Request, talk_id: str = ""):
        return reply(talks.questions(talk_id)) if token_ok(request.headers) else refused()

    @app.delete("/api/talk/{talk_id}")
    async def forget(talk_id: str, request: Request):
        return reply(talks.delete(talk_id)) if token_ok(request.headers) else refused()

    @app.post("/api/talk/{talk_id}/ticket")
    async def ticket(talk_id: str, request: Request):
        return reply(talks.ticket(talk_id)) if token_ok(request.headers) else refused()

    @app.get("/api/talk/{talk_id}/answers")
    async def answers(talk_id: str, request: Request):
        return reply(talks.answered(talk_id)) if token_ok(request.headers) else refused()

    @app.get("/api/talk/{talk_id}/report")
    async def practice_report(talk_id: str, request: Request, practice: int = 0):
        return reply(talks.report(talk_id, practice)) if token_ok(request.headers) else refused()

    @app.post("/api/talk/{talk_id}/next_round")
    async def next_round(talk_id: str, request: Request):
        body, no = await read(request)
        return no or reply(talks.next_round(talk_id, body))

    @app.websocket("/qa/ws/voice")              # the proposed outside path (wss://<host>/qa/ws/voice): works without rewriting at the ingress
    @app.websocket("/ws/voice")
    async def voice(ws: WebSocket):
        """The browser's connection. First message: {"cmd": "AUTH", "ticket": ...} (not in the address, so it is not logged)."""
        from .voice import VoiceSession, build_engine
        allowed = [o.strip() for o in os.environ.get("QA_ALLOWED_ORIGINS", "").split(",") if o.strip()]
        if allowed and ws.headers.get("origin") not in allowed: await ws.close(code=1008); return
        await ws.accept(); lock = asyncio.Lock(); session = None; talk = None
        async def send_event(d):
            async with lock: await ws.send_json(d)
        async def send_audio(b):
            async with lock: await ws.send_bytes(b)
        async def fail(message):
            try: await send_event({"type": "ERROR", "message": message}); await ws.close()
            except Exception: pass
        try:
            try: first = json.loads((await asyncio.wait_for(ws.receive_text(), AUTH_WAIT_S)))
            except (asyncio.TimeoutError, ValueError, KeyError): return await fail("접속 정보를 받지 못했어요")
            talk = talks.redeem(first.get("ticket")) if isinstance(first, dict) and first.get("cmd") == "AUTH" else None
            if talk is None: return await fail("접속권이 없거나 만료됐어요. 연습을 다시 시작해 주세요")
            try:
                stt, tts = (speech or _default_speech)()
                eng = build_engine(talk, engine_llm(talk) if engine_llm else None)
            except Exception as ex:
                print(f"[voice {talk.id}] start failed: {type(ex).__name__}", flush=True); return await fail("음성 서버를 준비하지 못했어요")
            if talk.voice is not None:                                  # one practice per presentation: the new one replaces the old
                old = talk.voice; await old.keep_unfinished()
                if talk.voice is old: talk.voice = None; talk.finish_practice(old.report(), old.typed); await old.close()
            session = talk.voice = VoiceSession(talk, eng, stt, tts, send_event, send_audio)
            while True:
                m = await asyncio.wait_for(ws.receive(), IDLE_S)
                if m.get("type") == "websocket.disconnect": break
                if session.state == "closed": break
                talk.used = __import__("time").monotonic()
                if m.get("bytes") is not None:
                    if len(m["bytes"]) <= MAX_FRAME: await session.audio(m["bytes"])
                    continue
                try: d = json.loads(m.get("text") or "")
                except ValueError: continue
                if not isinstance(d, dict): continue
                if d.get("cmd") == "END_SESSION": break
                if d.get("cmd") == "FINISH_ANSWER": session._bg(_guard(session.command(d), fail, talk.id))      # audio and END_SESSION keep being read
                else: await _guard(session.command(d), fail, talk.id)
        except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError): pass
        finally:
            if session is not None:
                try: await session.keep_unfinished()
                except Exception as ex: print(f"[voice {talk.id}] last answer not kept: {type(ex).__name__}", flush=True)
                await session.close()
                if talk.voice is session: talk.voice = None; talk.finish_practice(session.report(), session.typed)
            try: await ws.close()
            except Exception: pass

    @app.get("/health")
    async def health():
        return {"ok": True, "model_key": bool(os.environ.get("OPENAI_API_KEY")), "talks": len(talks.talks)}
    return app

app = create_app()
