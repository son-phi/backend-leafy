"""Leafy assistant API (tách khỏi server model ảnh, không cần torch).

Chạy:  .venv-chat\\Scripts\\python chat_server.py --port 8001
"""
from __future__ import annotations

import argparse
import logging

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from assistant.agent import run_chat
from assistant.config import settings
from assistant.firebase_repo import get_db, verify_id_token
from assistant.tools import ToolBox, clean

log = logging.getLogger("leafy.assistant")
app = FastAPI(title="Leafy Assistant", version="0.1.0")


def current_uid(authorization: str | None = Header(None), x_debug_uid: str | None = Header(None)) -> str:
    """App gửi `Authorization: Bearer <Firebase ID token>`. X-Debug-Uid chỉ dùng khi ASSISTANT_DEV_MODE=1."""
    if authorization and authorization.lower().startswith("bearer "):
        try:
            return verify_id_token(authorization[7:].strip())
        except Exception:
            raise HTTPException(401, "ID token không hợp lệ hoặc đã hết hạn")
    if settings.dev_mode and x_debug_uid:
        return x_debug_uid
    raise HTTPException(401, "Thiếu Authorization: Bearer <Firebase ID token>")


class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=20)


@app.get("/health")
def health():
    get_db()
    return {"ok": True, "model": settings.openai_model, "llmConfigured": bool(settings.openai_api_key)}


@app.post("/chat")
async def chat(req: ChatRequest, uid: str = Depends(current_uid)):
    try:
        r = await run_in_threadpool(run_chat, uid, req.message, [t.model_dump() for t in req.history])
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    log.info("chat uid=%s tools=%d ms=%d tokens=%s", uid[:6], len(r.tool_trace), r.latency_ms, r.usage)
    return {"answer": r.answer, "proposals": r.proposals, "toolTrace": r.tool_trace,
            "usage": r.usage, "latencyMs": r.latency_ms, "model": r.model}


# Endpoint không dùng LLM: app hiển thị trực tiếp, và dùng làm "đáp án chuẩn" khi đánh giá chatbot.
@app.get("/plants/priority")
async def plants_priority(top_k: int = 10, uid: str = Depends(current_uid)):
    return await run_in_threadpool(lambda: clean(ToolBox(uid).rank_plants_by_priority(top_k)))


@app.get("/plants/{plant_id}/assessment")
async def plant_assessment(plant_id: str, uid: str = Depends(current_uid)):
    return await run_in_threadpool(lambda: clean(ToolBox(uid).assess_plant_health(plant_id)))


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8001)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(app, host=a.host, port=a.port)
