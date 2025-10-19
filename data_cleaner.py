
from __future__ import annotations

import re
from hashlib import md5
from typing import Iterable, List, Set, Tuple


_UNICODE_PUNCT_MAP = {
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "—": "-",
    "–": "-",
    "…": "...",
}


def normalize_unicode_punct(text: str) -> str:
    for k, v in _UNICODE_PUNCT_MAP.items():
        text = text.replace(k, v)
    return text


_HEADER_FOOTER_RE = re.compile(
    r"^(page\s*\d+|\d+\s*/\s*\d+|copyright\s+\d{4}|all\s+rights\s+reserved)$",
    re.IGNORECASE,
)


def basic_denoise(text: str) -> str:
    """Apply simple denoising: punctuation normalization, whitespace collapsing,
    drop boilerplate header/footer-like lines, and join wrapped lines.
    """
    text = normalize_unicode_punct(text)

    lines = [l.strip() for l in text.splitlines()]
    cleaned_lines: List[str] = []
    for line in lines:
        if not line:
            cleaned_lines.append("")
            continue
        low = line.lower()
        if _HEADER_FOOTER_RE.match(low):
            continue
        # Collapse multiple spaces
        line = re.sub(r"\s+", " ", line)
        cleaned_lines.append(line)

    # Rebuild paragraphs by merging single line-break wraps
    paragraphs: List[str] = []
    buf: List[str] = []
    for line in cleaned_lines:
        if line == "":
            if buf:
                paragraphs.append(" ".join(buf).strip())
                buf = []
        else:
            buf.append(line)
    if buf:
        paragraphs.append(" ".join(buf).strip())

    return "\n\n".join(p for p in paragraphs if p)


def deduplicate_lines(text: str) -> str:
    """Remove duplicate lines preserving order."""
    seen: Set[str] = set()
    unique_lines: List[str] = []
    for line in text.splitlines():
        key = line.strip()
        if not key:
            unique_lines.append("")
            continue
        if key not in seen:
            seen.add(key)
            unique_lines.append(line)
    return "\n".join(unique_lines)


def deduplicate_chunks(chunks: Iterable[str]) -> List[str]:
    """Deduplicate chunks by MD5 hash, keeping first occurrence order."""
    seen: Set[str] = set()
    result: List[str] = []
    for ch in chunks:
        h = md5(ch.strip().encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            result.append(ch)
    return result


def clean_text(text: str) -> str:
    """High-level cleaning pipeline."""
    text = basic_denoise(text)
    text = deduplicate_lines(text)
    return text


