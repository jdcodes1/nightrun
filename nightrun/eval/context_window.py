"""Context window management - tracks token usage and manages RAG retrieval.

Ensures the agent stays within token budgets when constructing prompts.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TokenBudget:
    """Tracks token usage against a budget."""
    max_tokens: int = 180000
    used_tokens: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_tokens - self.used_tokens)

    @property
    def utilization(self) -> float:
        return self.used_tokens / self.max_tokens if self.max_tokens > 0 else 0.0

    def consume(self, tokens: int) -> bool:
        """Consume tokens. Returns False if would exceed budget."""
        if self.used_tokens + tokens > self.max_tokens:
            return False
        self.used_tokens += tokens
        return True

    def release(self, tokens: int) -> None:
        self.used_tokens = max(0, self.used_tokens - tokens)

    def reset(self) -> None:
        self.used_tokens = 0


def estimate_tokens(text: str) -> int:
    """Rough token estimation (4 chars per token)."""
    return len(text) // 4


@dataclass
class ContextChunk:
    """A chunk of context with metadata."""
    content: str
    source: str
    priority: int = 0  # higher = more important
    tokens: int = 0

    def __post_init__(self):
        if self.tokens == 0:
            self.tokens = estimate_tokens(self.content)


class ContextWindowManager:
    """Manages context window contents within token budget."""

    def __init__(self, budget: TokenBudget):
        self.budget = budget
        self.chunks: list[ContextChunk] = []
        self._system_reserved: int = 0

    def reserve_system(self, tokens: int) -> None:
        """Reserve tokens for system prompt."""
        self._system_reserved = tokens
        self.budget.consume(tokens)

    def add_chunk(self, chunk: ContextChunk) -> bool:
        """Add a context chunk if budget allows."""
        if chunk.tokens <= self.budget.remaining:
            self.chunks.append(chunk)
            self.budget.consume(chunk.tokens)
            return True
        return False

    def build_context(self) -> str:
        """Build final context string from chunks, sorted by priority."""
        sorted_chunks = sorted(self.chunks, key=lambda c: c.priority, reverse=True)
        return "\n\n".join(c.content for c in sorted_chunks)

    def evict_lowest_priority(self) -> Optional[ContextChunk]:
        """Remove and return the lowest priority chunk."""
        if not self.chunks:
            return None
        self.chunks.sort(key=lambda c: c.priority)
        removed = self.chunks.pop(0)
        self.budget.release(removed.tokens)
        return removed

    def summary(self) -> dict:
        return {
            "total_chunks": len(self.chunks),
            "tokens_used": self.budget.used_tokens,
            "tokens_remaining": self.budget.remaining,
            "utilization": f"{self.budget.utilization:.1%}",
        }


class RAGRetriever:
    """Stub for RAG retrieval of relevant experiment context."""

    def __init__(self):
        self._index: list[dict] = []

    def index_hypothesis(self, node_id: str, hypothesis: str, embedding: Optional[list[float]] = None) -> None:
        """Index a hypothesis for later retrieval."""
        self._index.append({
            "node_id": node_id,
            "hypothesis": hypothesis,
            "embedding": embedding,
        })

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search for similar hypotheses. Stub - returns most recent."""
        return self._index[-top_k:] if self._index else []
