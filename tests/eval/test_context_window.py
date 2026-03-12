import pytest
from nightrun.eval.context_window import (
    TokenBudget, ContextChunk, ContextWindowManager, RAGRetriever, estimate_tokens
)


class TestTokenBudget:
    def test_consume(self):
        b = TokenBudget(max_tokens=100)
        assert b.consume(50)
        assert b.remaining == 50
        assert not b.consume(60)

    def test_release(self):
        b = TokenBudget(max_tokens=100)
        b.consume(50)
        b.release(20)
        assert b.remaining == 70

    def test_utilization(self):
        b = TokenBudget(max_tokens=100)
        b.consume(75)
        assert b.utilization == 0.75

    def test_reset(self):
        b = TokenBudget(max_tokens=100)
        b.consume(50)
        b.reset()
        assert b.remaining == 100


class TestContextWindowManager:
    def test_add_chunk(self):
        budget = TokenBudget(max_tokens=1000)
        mgr = ContextWindowManager(budget)
        chunk = ContextChunk(content="Hello world", source="test", priority=1)
        assert mgr.add_chunk(chunk)
        assert len(mgr.chunks) == 1

    def test_budget_exceeded(self):
        budget = TokenBudget(max_tokens=10)
        mgr = ContextWindowManager(budget)
        chunk = ContextChunk(content="x" * 100, source="test")
        assert not mgr.add_chunk(chunk)

    def test_build_context_priority_order(self):
        budget = TokenBudget(max_tokens=10000)
        mgr = ContextWindowManager(budget)
        mgr.add_chunk(ContextChunk(content="low", source="a", priority=1))
        mgr.add_chunk(ContextChunk(content="high", source="b", priority=10))
        ctx = mgr.build_context()
        assert ctx.index("high") < ctx.index("low")

    def test_evict(self):
        budget = TokenBudget(max_tokens=10000)
        mgr = ContextWindowManager(budget)
        mgr.add_chunk(ContextChunk(content="low", source="a", priority=1))
        mgr.add_chunk(ContextChunk(content="high", source="b", priority=10))
        evicted = mgr.evict_lowest_priority()
        assert evicted.content == "low"
        assert len(mgr.chunks) == 1


class TestRAGRetriever:
    def test_index_and_search(self):
        rag = RAGRetriever()
        rag.index_hypothesis("n1", "Try lower learning rate")
        rag.index_hypothesis("n2", "Increase batch size")
        results = rag.search("learning rate", top_k=5)
        assert len(results) == 2

    def test_empty_search(self):
        rag = RAGRetriever()
        assert rag.search("anything") == []
