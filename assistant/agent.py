"""Vòng lặp agent: LLM (OpenAI function calling) ↔ tools trên dữ liệu Firebase."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from openai import OpenAI

from .config import settings
from .prompts import system_prompt
from .tools import TOOL_SPECS, ToolBox

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        if not settings.openai_api_key:
            raise RuntimeError("Thiếu OPENAI_API_KEY (đặt trong biến môi trường hoặc file .env).")
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


@dataclass
class ChatResult:
    answer: str
    proposals: list[dict] = field(default_factory=list)
    tool_trace: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    latency_ms: int = 0
    model: str = ""


def run_chat(uid: str, message: str, history: list[dict] | None = None, model: str | None = None) -> ChatResult:
    """history: các lượt trước [{role: user|assistant, content: str}] do client giữ (server không lưu trạng thái)."""
    t0 = time.time()
    model = model or settings.openai_model
    tools = ToolBox(uid)
    messages: list[dict] = [{"role": "system", "content": system_prompt(tools.plant_roster())}]
    for h in (history or [])[-12:]:
        if h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str):
            messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": message})

    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    answer = ""
    extra = {}
    if settings.reasoning_effort and model.startswith(("gpt-5", "o")):
        extra["reasoning_effort"] = settings.reasoning_effort
    for round_ in range(settings.max_tool_rounds + 1):
        last = round_ == settings.max_tool_rounds
        # Lượt đầu bắt buộc gọi tool: câu trả lời luôn phải dựa trên dữ liệu hệ thống, không trả lời "theo trí nhớ".
        choice = "none" if last else ("required" if round_ == 0 and settings.force_first_tool else "auto")
        resp = client().chat.completions.create(
            model=model, messages=messages, tools=TOOL_SPECS, tool_choice=choice, **extra,
        )
        if resp.usage:
            usage["prompt_tokens"] += resp.usage.prompt_tokens
            usage["completion_tokens"] += resp.usage.completion_tokens
        msg = resp.choices[0].message
        if not msg.tool_calls:
            answer = msg.content or ""
            break
        messages.append({"role": "assistant", "content": msg.content,
                         "tool_calls": [tc.model_dump(include={"id", "type", "function"}) for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": tools.call(tc.function.name, tc.function.arguments)})

    return ChatResult(answer=answer, proposals=tools.proposals, tool_trace=tools.evidence, usage=usage,
                      latency_ms=int((time.time() - t0) * 1000), model=model)


if __name__ == "__main__":  # dev: python -m assistant.agent <uid> "câu hỏi"
    import sys

    r = run_chat(sys.argv[1], " ".join(sys.argv[2:]))
    print(r.answer)
    print(json.dumps({"proposals": r.proposals, "tools": r.tool_trace, "usage": r.usage, "ms": r.latency_ms},
                     ensure_ascii=False, indent=2))
