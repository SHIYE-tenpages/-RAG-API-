from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Tuple


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


def split_to_paragraphs(text: str) -> List[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return paragraphs


def split_to_sentences(text: str) -> List[str]:
    # Fast path: if no sentence punctuation, return as single
    if not re.search(r"[.!?。！？]", text):
        return [text.strip()] if text.strip() else []
    parts = SENTENCE_SPLIT_RE.split(text)
    sentences: List[str] = []
    for part in parts:
        part = part.strip()
        if part:
            sentences.append(part)
    return sentences


def _merge_with_overlap(units: Sequence[str], max_chars: int, overlap_chars: int) -> List[str]:
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0

    def flush_buffer():
        nonlocal buf, buf_len
        if not buf:
            return
        chunk = " ".join(buf).strip()
        if chunk:
            chunks.append(chunk)
        buf = []
        buf_len = 0

    for unit in units:
        unit_len = len(unit)
        if unit_len > max_chars:
            # Fallback: hard cut long unit
            flush_buffer()
            start = 0
            while start < unit_len:
                end = min(start + max_chars, unit_len)
                chunks.append(unit[start:end])
                start = max(end - overlap_chars, end)
            continue

        if buf_len + (1 if buf else 0) + unit_len <= max_chars:
            if buf:
                buf.append(unit)
                buf_len += 1 + unit_len
            else:
                buf = [unit]
                buf_len = unit_len
        else:
            flush_buffer()
            # add overlap from previous chunk tail if needed
            if overlap_chars > 0 and chunks:
                previous = chunks[-1]
                tail = previous[-overlap_chars:]
                if tail:
                    buf = [tail, unit]
                    buf_len = len(tail) + 1 + unit_len
                else:
                    buf = [unit]
                    buf_len = unit_len
            else:
                buf = [unit]
                buf_len = unit_len

    flush_buffer()
    return chunks


def chunk_by_sentences(text: str, max_chars: int = 500, overlap_chars: int = 100) -> List[str]:
    sentences = split_to_sentences(text)
    if not sentences:
        return []
    return _merge_with_overlap(sentences, max_chars=max_chars, overlap_chars=overlap_chars)


def chunk_by_paragraphs(text: str, max_chars: int = 1000, overlap_chars: int = 150) -> List[str]:
    paragraphs = split_to_paragraphs(text)
    if not paragraphs:
        return []
    return _merge_with_overlap(paragraphs, max_chars=max_chars, overlap_chars=overlap_chars)


def recursive_chunk(text: str, max_chars: int = 800, overlap_chars: int = 120) -> List[str]:
    """Recursive chunking that first tries paragraphs, then sentences, then hard split.

    This aims to preserve semantic units while staying under size limits.
    """
    if len(text) <= max_chars:
        return [text]

    paras = split_to_paragraphs(text)
    if len(" ".join(paras)) <= max_chars:
        return [" ".join(paras)]
    para_chunks = _merge_with_overlap(paras, max_chars=max_chars, overlap_chars=overlap_chars)

    refined: List[str] = []
    for ch in para_chunks:
        if len(ch) <= max_chars:
            refined.append(ch)
        else:
            # Split by sentences and re-merge
            sent_chunks = _merge_with_overlap(
                split_to_sentences(ch), max_chars=max_chars, overlap_chars=overlap_chars
            )
            for s in sent_chunks:
                if len(s) <= max_chars:
                    refined.append(s)
                else:
                    # Hard split long residuals
                    start = 0
                    while start < len(s):
                        end = min(start + max_chars, len(s))
                        refined.append(s[start:end])
                        start = max(end - overlap_chars, end)
    return refined


