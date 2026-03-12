import pytest
from nightrun.eval.harness import DryRunHarness, HarnessConfig, HarnessRunner, get_harness


class TestDryRunHarness:
    @pytest.fixture
    def config(self):
        return HarnessConfig(dataset_path="/tmp/test.jsonl", metric_name="accuracy", seeds=[42, 43, 44])

    @pytest.mark.asyncio
    async def test_run_produces_results(self, config):
        harness = DryRunHarness(config)
        results = await harness.run()
        assert len(results) == 3
        for r in results:
            assert r.metric_name == "accuracy"
            assert 0.0 <= r.metric_value <= 1.5

    @pytest.mark.asyncio
    async def test_deterministic_with_same_seed(self, config):
        h1 = DryRunHarness(config)
        h2 = DryRunHarness(config)
        r1 = await h1.run()
        r2 = await h2.run()
        for a, b in zip(r1, r2):
            assert a.metric_value == b.metric_value

    def test_validate_config(self, config):
        harness = DryRunHarness(config)
        assert harness.validate_config() == []

    def test_validate_config_missing_dataset(self):
        config = HarnessConfig(dataset_path="")
        harness = DryRunHarness(config)
        errors = harness.validate_config()
        assert len(errors) > 0


class TestHarnessRunner:
    @pytest.mark.asyncio
    async def test_multi_seed(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", seeds=[42, 43, 44])
        harness = DryRunHarness(config)
        runner = HarnessRunner(harness)
        result = await runner.run_multi_seed()
        assert result["num_seeds"] == 3
        assert "mean_value" in result


class TestGetHarness:
    def test_dry_run(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl")
        h = get_harness(config, dry_run=True)
        assert isinstance(h, DryRunHarness)

    def test_unknown_framework(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="unknown")
        with pytest.raises(ValueError):
            get_harness(config, dry_run=False)
