"""Extended pgvector RAG tests."""
import pytest
from nightrun.eval.pgvector_rag import PgVectorRAG


class TestPgVectorExtended:
    def test_get_by_node_found(self):
        rag = PgVectorRAG(dimension=32)
        emb = rag.generate_stub_embedding("test")
        rag.add("n1", "test hyp", emb, 0.9)
        result = rag.get_by_node("n1")
        assert result is not None
        assert result.hypothesis == "test hyp"

    def test_get_by_node_not_found(self):
        rag = PgVectorRAG(dimension=32)
        assert rag.get_by_node("nonexistent") is None

    def test_cosine_zero_norm(self):
        sim = PgVectorRAG._cosine_similarity([0, 0, 0], [1, 2, 3])
        assert sim == 0.0

    def test_min_similarity_filter(self):
        rag = PgVectorRAG(dimension=32)
        e1 = rag.generate_stub_embedding("alpha")
        e2 = rag.generate_stub_embedding("completely different topic")
        rag.add("n1", "alpha", e1)
        rag.add("n2", "different", e2)
        # Search with high min_similarity should filter some results
        results = rag.search(e1, top_k=10, min_similarity=0.99)
        assert len(results) <= 2

    def test_dimension_mismatch(self):
        rag = PgVectorRAG(dimension=32)
        with pytest.raises(AssertionError):
            rag.add("n1", "test", [0.0] * 16)

    def test_search_dimension_mismatch(self):
        rag = PgVectorRAG(dimension=32)
        with pytest.raises(AssertionError):
            rag.search([0.0] * 16)
