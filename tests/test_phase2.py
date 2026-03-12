"""Phase 2 tests."""
import pytest
from nightrun.billing.stripe_billing import BillingManager, BillingTier, TIER_CONFIGS
from nightrun.integrations.wandb_export import WandbExporter, WandbRunConfig
from nightrun.eval.latency import LatencyEvaluator, LatencyConfig
from nightrun.eval.pgvector_rag import PgVectorRAG


class TestBilling:
    def test_starter_tier(self):
        mgr = BillingManager()
        invoice = mgr.compute_invoice("user1")
        assert invoice.tier == BillingTier.STARTER
        assert invoice.total_cost_cents == 0

    def test_overage_billing(self):
        mgr = BillingManager()
        mgr.set_tier("user1", BillingTier.GROWTH)
        mgr.record_usage("user1", 60.0)  # 10 hours overage
        invoice = mgr.compute_invoice("user1")
        assert invoice.overage_hours == 10.0
        assert invoice.overage_cost_cents == 2000  # 10 * 200 cents
        assert invoice.total_cost_cents == 4900 + 2000

    def test_budget_check(self):
        mgr = BillingManager()
        mgr.set_tier("user1", BillingTier.STARTER)
        assert mgr.check_budget("user1", 5.0)
        mgr.record_usage("user1", 25.0)
        assert not mgr.check_budget("user1", 10.0)

    def test_team_no_limit(self):
        mgr = BillingManager()
        mgr.set_tier("user1", BillingTier.TEAM)
        assert mgr.check_budget("user1", 1000.0)

    def test_reset_usage(self):
        mgr = BillingManager()
        mgr.record_usage("user1", 10.0)
        mgr.reset_usage("user1")
        assert mgr.get_usage("user1") == 0.0


class TestWandbExport:
    def test_no_api_key_skips(self):
        exporter = WandbExporter()
        result = exporter.log_experiment("n1", {"acc": 0.9}, {"lr": 1e-4})
        assert result["status"] == "skipped"

    def test_export_session(self):
        exporter = WandbExporter()
        results = exporter.export_session("s1", [
            {"node_id": "n1", "metrics": {"acc": 0.9}, "config": {}},
            {"node_id": "n2", "metrics": {"acc": 0.95}, "config": {}},
        ])
        assert len(results) == 2
        assert all(r["status"] == "skipped" for r in results)


class TestLatencyEval:
    def test_quality_gate_pass(self):
        evaluator = LatencyEvaluator(LatencyConfig(quality_threshold=0.8))
        result = evaluator.stage1_quality(0.9)
        assert result.passed

    def test_quality_gate_fail(self):
        evaluator = LatencyEvaluator(LatencyConfig(quality_threshold=0.8))
        result = evaluator.stage1_quality(0.7)
        assert not result.passed

    def test_latency_estimate(self):
        evaluator = LatencyEvaluator(LatencyConfig(estimated_latency_ms=5))
        result = evaluator.stage2_estimate(model_params_m=700)
        assert not result.passed  # 700M params estimated ~7ms exceeds 5ms threshold

    def test_pipeline_stops_on_failure(self):
        evaluator = LatencyEvaluator(LatencyConfig(quality_threshold=0.9))
        results = evaluator.run_pipeline(quality_score=0.5, model_params_m=100)
        assert len(results) == 1  # Only stage 1 ran

    def test_full_pipeline(self):
        evaluator = LatencyEvaluator(LatencyConfig(
            quality_threshold=0.5,
            estimated_latency_ms=1000,
            benchmark_latency_ms=1000,
        ))
        results = evaluator.run_pipeline(quality_score=0.8, model_params_m=100)
        assert len(results) == 3
        assert all(r.passed for r in results)


class TestPgVectorRAG:
    def test_add_and_search(self):
        rag = PgVectorRAG(dimension=32)
        emb = rag.generate_stub_embedding("test hypothesis")
        rag.add("n1", "test hypothesis", emb, 0.9)

        results = rag.search(emb, top_k=5)
        assert len(results) == 1
        assert results[0][1] > 0.99  # cosine similarity should be ~1.0

    def test_similarity_ordering(self):
        rag = PgVectorRAG(dimension=32)
        e1 = rag.generate_stub_embedding("learning rate")
        e2 = rag.generate_stub_embedding("batch size")
        e_query = rag.generate_stub_embedding("learning rate")

        rag.add("n1", "learning rate", e1)
        rag.add("n2", "batch size", e2)

        results = rag.search(e_query, top_k=2)
        assert results[0][0].hypothesis == "learning rate"

    def test_empty_search(self):
        rag = PgVectorRAG(dimension=32)
        emb = [0.0] * 32
        assert rag.search(emb) == []

    def test_size(self):
        rag = PgVectorRAG(dimension=32)
        assert rag.size() == 0
        rag.add("n1", "test", rag.generate_stub_embedding("test"))
        assert rag.size() == 1
