from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import logging
import tempfile
from pydantic import BaseModel

from data_loader import load_file
from data_cleaner import clean_text
from chunker import recursive_chunk
from vector_store import InMemoryTfidfVectorStore
from prompt_templates import build_prompt
from llm import get_llm


logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG API")
app.mount("/static", StaticFiles(directory="static", html=True), name="static")


class SearchRequest(BaseModel):
    query: str
    k: int = 5
    offset: int = 0


class AnswerRequest(BaseModel):
    query: str
    k: int = 5
    offset: int = 0
    provider: str | None = None
    model: str | None = None


class SearchResponse(BaseModel):
    indices: List[int]
    chunks: List[str]


class AnswerResponse(BaseModel):
    answer: str
    indices: List[int]


# Simple in-memory state
STORE = InMemoryTfidfVectorStore.create()
CHUNKS: List[str] = []


@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...), chunk_max_chars: int = 800, chunk_overlap_chars: int = 120):
    global CHUNKS, STORE
    texts: List[str] = []
    for f in files:
        data = await f.read()
        suffix = Path(f.filename).suffix.lower()
        if suffix == ".txt":
            content = data.decode("utf-8", errors="ignore")
        else:
            # Persist temp cross-platform and reuse existing loaders for pdf/docx
            tmp_dir = Path(tempfile.gettempdir())
            tmp_path = tmp_dir / f"rag_{f.filename}"
            tmp_path.write_bytes(data)
            content = load_file(tmp_path)
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
        texts.append(content)
    cleaned = clean_text("\n\n".join(texts))
    CHUNKS = recursive_chunk(cleaned, max_chars=chunk_max_chars, overlap_chars=chunk_overlap_chars)
    STORE = InMemoryTfidfVectorStore.create()
    STORE.add_texts(CHUNKS)
    logger.info("Indexed %d chunks", len(CHUNKS))
    return {"chunks": len(CHUNKS)}


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    results = STORE.top_k(req.query, k=req.k, offset=req.offset)
    indices = [i for i, _ in results]
    return SearchResponse(indices=indices, chunks=[CHUNKS[i] for i in indices])


@app.post("/answer", response_model=AnswerResponse)
async def answer(req: AnswerRequest):
    results = STORE.top_k(req.query, k=req.k, offset=req.offset)
    indices = [i for i, _ in results]
    context = [CHUNKS[i] for i in indices]
    prompt = build_prompt(req.query, context)
    llm = get_llm(provider=req.provider, model=req.model)
    ans = llm.generate(prompt)
    return AnswerResponse(answer=ans, indices=indices)


@app.get("/")
async def root_index():
    index_path = Path("static/index.html")
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "RAG API running. Open /docs for API docs."}


