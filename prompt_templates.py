from __future__ import annotations

from typing import Sequence


def build_prompt(query: str, context_chunks: Sequence[str]) -> str:
    context = "\n\n".join(f"[Chunk {i+1}]\n{c}" for i, c in enumerate(context_chunks))
    template = (
        "You are a helpful assistant. Use the following context to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer concisely and cite chunk numbers when relevant."
    )
    return template


