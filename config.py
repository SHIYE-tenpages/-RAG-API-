from __future__ import annotations

import os


def getenv(key: str, default: str | None = None) -> str | None:
    val = os.getenv(key)
    return val if val is not None else default


LLM_PROVIDER = getenv("LLM_PROVIDER", "mock")  # mock|openai
OPENAI_API_KEY = getenv("OPENAI_API_KEY")
OPENAI_MODEL = getenv("OPENAI_MODEL", "gpt-4o-mini")

# API settings
HOST = getenv("HOST", "0.0.0.0")
PORT = int(getenv("PORT", "8000"))


