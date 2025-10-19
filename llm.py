from __future__ import annotations

from typing import Optional

from config import LLM_PROVIDER, OPENAI_API_KEY, OPENAI_MODEL


class LLM:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class MockLLM(LLM):
    def generate(self, prompt: str) -> str:
        return "[LLM OUTPUT]\n" + (prompt[:800] + ("..." if len(prompt) > 800 else ""))


class OpenAILLM(LLM):
    def __init__(self, api_key: Optional[str], model: str):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI provider")
        try:
            from openai import OpenAI  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError("pip install openai") from exc
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        # Using responses API (stable)
        resp = self.client.responses.create(
            model=self.model,
            input=prompt,
        )
        return resp.output_text


def get_llm(provider: str | None = None, model: str | None = None) -> LLM:
    """Return an LLM instance. If provider/model are None, use env config."""
    p = (provider or LLM_PROVIDER or "mock").lower()
    m = model or OPENAI_MODEL or "gpt-4o-mini"
    if p == "openai":
        return OpenAILLM(OPENAI_API_KEY, m)
    return MockLLM()


