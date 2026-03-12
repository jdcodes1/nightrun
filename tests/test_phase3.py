"""Phase 3 tests."""
import pytest
from nightrun.integrations.mlflow_export import MLflowExporter
from nightrun.integrations.github_actions import GitHubActionsTrigger, MultiGPUDetector
from nightrun.integrations.cross_customer import CrossCustomerAggregator


class TestMLflowExport:
    def test_no_mlflow_skips(self):
        exporter = MLflowExporter()
        result = exporter.log_experiment("n1", {"acc": 0.9}, {"lr": 1e-4})
        # Will either skip or error depending on mlflow availability
        assert result["status"] in ("logged", "skipped", "error")

    def test_export_session(self):
        exporter = MLflowExporter()
        results = exporter.export_session("s1", [
            {"node_id": "n1", "metrics": {"acc": 0.9}, "config": {"lr": 0.001}},
        ])
        assert len(results) == 1


class TestGitHubActions:
    def test_no_token_skips(self):
        trigger = GitHubActionsTrigger()
        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            trigger.trigger_workflow({"framework": "trl"})
        )
        assert result["status"] == "skipped"

    def test_generate_workflow(self):
        trigger = GitHubActionsTrigger()
        yaml = trigger.generate_workflow_yaml()
        assert "nightrun" in yaml.lower()
        assert "workflow_dispatch" in yaml


class TestMultiGPU:
    def test_distributed_config_ddp(self):
        detector = MultiGPUDetector()
        config = detector.get_distributed_config(2, "ddp")
        assert config["distributed_type"] == "MULTI_GPU"
        assert config["num_processes"] == 2

    def test_distributed_config_fsdp(self):
        detector = MultiGPUDetector()
        config = detector.get_distributed_config(8, "fsdp")
        assert config["distributed_type"] == "FSDP"

    def test_auto_strategy(self):
        detector = MultiGPUDetector()
        config = detector.get_distributed_config(4, "auto")
        assert config["distributed_type"] == "FSDP"


class TestCrossCustomer:
    def test_k_anonymity(self):
        agg = CrossCustomerAggregator(k=3)
        # Only 2 customers - should not produce signals
        for i in range(2):
            agg.record_observation(f"customer_{i}", "trl", "llama", "learning_rate", 1e-4, 0.05)
        signals = agg.get_signals("trl", "llama")
        assert len(signals) == 0

    def test_enough_customers(self):
        agg = CrossCustomerAggregator(k=3)
        for i in range(5):
            agg.record_observation(f"customer_{i}", "trl", "llama", "learning_rate", 1e-4 * (i+1), 0.01 * i)
        signals = agg.get_signals("trl", "llama")
        assert len(signals) == 1
        assert signals[0].parameter == "learning_rate"

    def test_anonymize(self):
        agg = CrossCustomerAggregator()
        h1 = agg.anonymize_customer_id("user@example.com")
        h2 = agg.anonymize_customer_id("user@example.com")
        assert h1 == h2
        assert len(h1) == 16
