"""Document-only question materials straight from the analysis engine (GET /api/projects/{pid}/qa_materials).
DEVELOPMENT use: in the service the backend calls the engine and passes the rows on to /api/qa_materials.
Address and token come from the environment only, so a request body can never point this server at another host."""
from __future__ import annotations
import os, re, httpx

async def fetch_document_materials(project_id: str, client: httpx.AsyncClient | None = None) -> dict:
    """-> the engine's JSON. Raises ValueError with a readable reason; the caller carries on without materials."""
    base = os.environ.get("ENGINE_URL", "").rstrip("/")
    if not base: raise ValueError("ENGINE_URL이 설정되지 않았어요")
    if not re.fullmatch(r"[A-Za-z0-9\-]{1,64}", project_id or ""): raise ValueError("프로젝트 번호 형식이 아니에요")
    token = os.environ.get("ENGINE_TOKEN")
    c = client or httpx.AsyncClient(timeout=10.0)
    try:
        r = await c.get(f"{base}/api/projects/{project_id}/qa_materials", headers={"X-Engine-Token": token} if token else {})
    except httpx.HTTPError as ex: raise ValueError(f"엔진에 연결하지 못했어요 ({type(ex).__name__})")
    finally:
        if client is None: await c.aclose()
    if r.status_code != 200: raise ValueError(f"엔진 응답 {r.status_code}")
    try: d = r.json()
    except Exception: raise ValueError("엔진 응답을 읽지 못했어요")
    if not isinstance(d, dict) or not isinstance(d.get("qa_materials"), list): raise ValueError("qa_materials가 없는 응답이에요")
    return d
