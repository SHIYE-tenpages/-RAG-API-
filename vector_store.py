from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple


class EmbeddingBackend:
    def fit_transform(self, docs: Sequence[str]):
        raise NotImplementedError

    def transform(self, docs: Sequence[str]):
        raise NotImplementedError


class TfidfBackend(EmbeddingBackend):
    def __init__(self):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "scikit-learn is required for TF-IDF embeddings. Install with: pip install scikit-learn"
            ) from exc
        self.vectorizer = TfidfVectorizer(stop_words="english")

    def fit_transform(self, docs: Sequence[str]):
        return self.vectorizer.fit_transform(docs)

    def transform(self, docs: Sequence[str]):
        return self.vectorizer.transform(docs)


class HashBackend(EmbeddingBackend):
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _embed_one(self, text: str):
        import numpy as np

        vec = np.zeros(self.dim, dtype=float)
        for token in text.split():
            h = hash(token) % self.dim
            vec[h] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def fit_transform(self, docs: Sequence[str]):
        import numpy as np

        return np.vstack([self._embed_one(d) for d in docs])

    def transform(self, docs: Sequence[str]):
        import numpy as np

        return np.vstack([self._embed_one(d) for d in docs])


def _cosine_sim_matrix(A, B):
    import numpy as np

    if hasattr(A, "toarray"):
        A = A.toarray()
    if hasattr(B, "toarray"):
        B = B.toarray()
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return A_norm @ B_norm.T


class VectorStore:
    def add_texts(self, texts: Sequence[str]) -> None:
        raise NotImplementedError

    def top_k(self, query: str, k: int = 5, offset: int = 0) -> List[Tuple[int, float]]:
        """Return (index, score) sorted by similarity desc with optional offset for pagination."""
        raise NotImplementedError


@dataclass
class InMemoryTfidfVectorStore(VectorStore):
    texts: List[str]
    backend: EmbeddingBackend
    embeddings: object | None = None

    @classmethod
    def create(cls, backend: EmbeddingBackend | None = None) -> "InMemoryTfidfVectorStore":
        if backend is None:
            try:
                backend = TfidfBackend()
            except Exception:
                backend = HashBackend()
        return cls(texts=[], backend=backend, embeddings=None)

    def add_texts(self, texts: Sequence[str]) -> None:
        self.texts.extend(list(texts))
        self.embeddings = self.backend.fit_transform(self.texts)

    def top_k(self, query: str, k: int = 5, offset: int = 0) -> List[Tuple[int, float]]:
        import numpy as np

        if not self.texts:
            return []
        assert self.embeddings is not None
        q_vec = self.backend.transform([query])
        sims = _cosine_sim_matrix(q_vec, self.embeddings)[0]
        order = np.argsort(-sims)
        start = max(0, int(offset))
        end = max(start, start + int(k))
        idx = order[start:end]
        return [(int(i), float(sims[i])) for i in idx]


class ChromaVectorStore(VectorStore):
    def __init__(self, collection_name: str = "docs"):
        raise ImportError(
            "Chroma placeholder. Install and implement: pip install chromadb"
        )

    def add_texts(self, texts: Sequence[str]) -> None:  # pragma: no cover
        raise NotImplementedError

    def top_k(self, query: str, k: int = 5) -> List[Tuple[int, float]]:  # pragma: no cover
        raise NotImplementedError


class MilvusVectorStore(VectorStore):
    def __init__(self, collection_name: str = "docs"):
        raise ImportError(
            "Milvus placeholder. Install and implement: pip install pymilvus"
        )

    def add_texts(self, texts: Sequence[str]) -> None:  # pragma: no cover
        raise NotImplementedError

    def top_k(self, query: str, k: int = 5) -> List[Tuple[int, float]]:  # pragma: no cover
        raise NotImplementedError


