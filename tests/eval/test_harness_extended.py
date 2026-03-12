"""Extended harness tests for GPU framework harnesses and validation."""
import pytest
from nightrun.eval.harness import (
    TRLHarness, AxolotlHarness, UnslothHarness, LLaMAFactoryHarness,
    HarnessConfig, get_harness, HarnessRunner, DryRunHarness
)


class TestTRLHarness:
    def test_validate_missing_model(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="trl")
        h = TRLHarness(config)
        errors = h.validate_config()
        assert "model_path" in errors[0]

    def test_validate_missing_dataset(self):
        config = HarnessConfig(dataset_path="", framework="trl", model_path="/tmp/model")
        h = TRLHarness(config)
        errors = h.validate_config()
        assert "dataset_path" in errors[0]

    def test_validate_valid(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="trl", model_path="/tmp/model")
        h = TRLHarness(config)
        assert h.validate_config() == []

    @pytest.mark.asyncio
    async def test_run_raises(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="trl", model_path="/tmp/model")
        h = TRLHarness(config)
        with pytest.raises(NotImplementedError):
            await h.run()


class TestAxolotlHarness:
    def test_validate_missing_dataset(self):
        config = HarnessConfig(dataset_path="", framework="axolotl")
        h = AxolotlHarness(config)
        assert len(h.validate_config()) > 0

    def test_validate_valid(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="axolotl")
        h = AxolotlHarness(config)
        assert h.validate_config() == []

    @pytest.mark.asyncio
    async def test_run_raises(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="axolotl")
        with pytest.raises(NotImplementedError):
            await AxolotlHarness(config).run()


class TestUnslothHarness:
    def test_validate_missing_model(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="unsloth")
        h = UnslothHarness(config)
        errors = h.validate_config()
        assert any("model_path" in e for e in errors)

    def test_validate_valid(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="unsloth", model_path="/tmp/m")
        assert UnslothHarness(config).validate_config() == []

    @pytest.mark.asyncio
    async def test_run_raises(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="unsloth", model_path="/m")
        with pytest.raises(NotImplementedError):
            await UnslothHarness(config).run()


class TestLLaMAFactoryHarness:
    def test_validate_missing_dataset(self):
        config = HarnessConfig(dataset_path="", framework="llama_factory")
        assert len(LLaMAFactoryHarness(config).validate_config()) > 0

    def test_validate_valid(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="llama_factory")
        assert LLaMAFactoryHarness(config).validate_config() == []

    @pytest.mark.asyncio
    async def test_run_raises(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", framework="llama_factory")
        with pytest.raises(NotImplementedError):
            await LLaMAFactoryHarness(config).run()


class TestGetHarnessFactory:
    def test_trl(self):
        config = HarnessConfig(dataset_path="/tmp/t", framework="trl")
        assert isinstance(get_harness(config, dry_run=False), TRLHarness)

    def test_axolotl(self):
        config = HarnessConfig(dataset_path="/tmp/t", framework="axolotl")
        assert isinstance(get_harness(config, dry_run=False), AxolotlHarness)

    def test_unsloth(self):
        config = HarnessConfig(dataset_path="/tmp/t", framework="unsloth")
        assert isinstance(get_harness(config, dry_run=False), UnslothHarness)

    def test_llama_factory(self):
        config = HarnessConfig(dataset_path="/tmp/t", framework="llama_factory")
        assert isinstance(get_harness(config, dry_run=False), LLaMAFactoryHarness)


class TestHarnessRunnerEmpty:
    @pytest.mark.asyncio
    async def test_mock_no_results(self):
        config = HarnessConfig(dataset_path="/tmp/test.jsonl", seeds=[])
        harness = DryRunHarness(config)
        runner = HarnessRunner(harness)
        result = await runner.run_multi_seed()
        assert "error" in result
