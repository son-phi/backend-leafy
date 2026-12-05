"""Cấu hình trợ lý, đọc từ biến môi trường (và file .env nếu có)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # python-dotenv là tuỳ chọn
    pass


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # Firebase: đường dẫn tới service account JSON của project leafyapp-cf95a
    firebase_credentials: str = os.getenv("FIREBASE_CREDENTIALS", r"D:\DATN\keys\leafyapp-admin.json")

    # OpenAI
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-5-mini")
    max_tool_rounds: int = int(os.getenv("ASSISTANT_MAX_TOOL_ROUNDS", "6"))
    # Model suy luận (gpt-5*, o*): low cho nhanh và rẻ; để trống để dùng mặc định của OpenAI
    reasoning_effort: str | None = os.getenv("OPENAI_REASONING_EFFORT", "low") or None
    force_first_tool: bool = _bool("ASSISTANT_FORCE_FIRST_TOOL", True)

    # Dữ liệu cảm biến
    sensor_default_hours: int = int(os.getenv("SENSOR_DEFAULT_HOURS", "24"))
    sensor_max_hours: int = int(os.getenv("SENSOR_MAX_HOURS", "168"))
    sensor_max_docs: int = int(os.getenv("SENSOR_MAX_DOCS", "6000"))
    # Mẫu cảm biến cũ hơn ngưỡng này coi như node mất kết nối
    stale_minutes: int = int(os.getenv("SENSOR_STALE_MINUTES", "30"))

    # Disease/species API (main.py) để chẩn đoán ảnh trong lúc chat
    vision_api_url: str = os.getenv("VISION_API_URL", "http://127.0.0.1:8000")

    # Dev: cho phép header X-Debug-Uid thay cho Firebase ID token. KHÔNG bật khi public.
    dev_mode: bool = _bool("ASSISTANT_DEV_MODE", False)

    timezone: ZoneInfo = ZoneInfo(os.getenv("ASSISTANT_TZ", "Asia/Ho_Chi_Minh"))


settings = Settings()
