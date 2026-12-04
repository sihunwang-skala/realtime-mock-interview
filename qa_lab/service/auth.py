"""One shared token between the backend and Q&A, sent as X-QA-Token. Compared in constant time and never logged."""
from __future__ import annotations
import hmac, os

HEADER = "x-qa-token"
MIN_LEN = 16

def token_ok(headers) -> bool:
    """True when no token is configured (local development only: the service app refuses to start that way unless told to)."""
    want = os.environ.get("QA_TOKEN") or ""
    if not want: return True
    return hmac.compare_digest(str(headers.get(HEADER) or "").encode(), want.encode())

def require_configured():
    t = os.environ.get("QA_TOKEN") or ""
    if len(t) >= MIN_LEN: return
    if not t and os.environ.get("QA_ALLOW_NO_TOKEN") == "1": return
    raise RuntimeError(f"QA_TOKEN({MIN_LEN}자 이상)을 설정해야 해요. 내 컴퓨터에서만 시험할 때는 QA_ALLOW_NO_TOKEN=1")
