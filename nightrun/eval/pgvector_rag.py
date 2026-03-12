"""pgvector RAG - hypothesis embeddings and similarity search.

Uses pgvector to store and search hypothesis embeddings for
relevant context retrieval during experiment planning.
"""
import hashlib
from dataclasses import dataclass, field
from typing import Optional
import math


@dataclass
class HypothesisEmbedding:
    node_id: str
    hypothesis: str
    embedding: list[float]
    metric_value: Optional[float] = None
    metadata: dict = field(default_factory=dict)


class PgVectorRAG:
    """In-memory vector store (production would use pgvector)."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self._store: list[HypothesisEmbedding] = []

    def add(self, node_id: str, hypothesis: str, embedding: list[float],
            metric_value: Optional[float] = None, metadata: Optional[dict] = None) -> None:
        """Add a hypothesis embedding to the store."""
        assert len(embedding) == self.dimension, f"Expected {self.dimension}d, got {len(embedding)}d"
        self._store.append(HypothesisEmbedding(
            node_id=node_id,
            hypothesis=hypothesis,
            embedding=embedding,
            metric_value=metric_value,
            metadata=metadata or {},
        ))

    def search(self, query_embedding: list[float], top_k: int = 5,
               min_similarity: float = 0.0) -> list[tuple[HypothesisEmbedding, float]]:
        """Search for similar hypotheses by cosine similarity."""
        assert len(query_embedding) == self.dimension

        results = []
        for item in self._store:
            sim = self._cosine_similarity(query_embedding, item.embedding)
            if sim >= min_similarity:
                results.append((item, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def get_by_node(self, node_id: str) -> Optional[HypothesisEmbedding]:
        for item in self._store:
            if item.node_id == node_id:
                return item
        return None

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def size(self) -> int:
        return len(self._store)

    def generate_stub_embedding(self, text: str) -> list[float]:
        """Generate a deterministic stub embedding from text hash."""
        h = hashlib.sha256(text.encode()).digest()
        # Convert bytes to floats, normalize
        raw = [b / 255.0 for b in h]
        # Pad/truncate to dimension
        while len(raw) < self.dimension:
            raw.extend(raw)
        raw = raw[:self.dimension]
        # Normalize
        norm = math.sqrt(sum(x*x for x in raw))
        return [x / norm for x in raw] if norm > 0 else raw
