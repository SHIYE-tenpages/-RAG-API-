from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional


def load_text(path: str | Path, encoding: str = "utf-8") -> str:
    """Load plain text file contents.
    Args:
        path: File path to a .txt file.
        encoding: File encoding.
    Returns:
        Raw text content.
    """
    file_path = Path(path)
    with file_path.open("r", encoding=encoding, errors="ignore") as f:
        return f.read()


def load_pdf(path: str | Path) -> str:
    """Load text from a PDF file using PyPDF2 if available.
    Raises:
        ImportError: If PyPDF2 is not installed.
    """
    try:
        import PyPDF2  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "PyPDF2 is required for PDF loading. Install with: pip install PyPDF2"
        ) from exc

    file_path = Path(path)
    with file_path.open("rb") as f:
        reader = PyPDF2.PdfReader(f)
        pages_text: List[str] = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages_text.append(text)
    return "\n".join(pages_text)


def load_docx(path: str | Path) -> str:
    """Load text from a DOCX file using python-docx if available.
    Raises:
        ImportError: If python-docx is not installed.
    """
    try:
        from docx import Document  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "python-docx is required for DOCX loading. Install with: pip install python-docx"
        ) from exc

    document = Document(str(path))
    paragraphs = [p.text for p in document.paragraphs]
    return "\n".join(paragraphs)


def load_file(path: str | Path, encoding: str = "utf-8") -> str:
    """Load text from a supported file by extension.
    Supported: .txt, .pdf, .docx
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return load_text(file_path, encoding=encoding)
    if suffix == ".pdf":
        return load_pdf(file_path)
    if suffix == ".docx":
        return load_docx(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")


def load_files(paths: Iterable[str | Path], encoding: str = "utf-8") -> str:
    """Load and concatenate multiple files into a single text string.
    A double newline is inserted between files to keep boundaries soft.
    """
    texts: List[str] = []
    for p in paths:
        texts.append(load_file(p, encoding=encoding))
    return "\n\n".join(texts)


