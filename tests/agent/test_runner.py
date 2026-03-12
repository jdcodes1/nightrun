import pytest
from nightrun.agent.runner import AgentRunner, RunnerConfig
from nightrun.spec.engine import ExperimentSpec


class TestAgentRunner:
    @pytest.fixture
    def spec(self):
        return ExperimentSpec(
            framework="trl",
            base_model="test-model",
            dataset_path="/tmp/test.jsonl",
            config={"learning_rate": 1e-4},
            metric_name="accuracy",
            seeds=[42, 43],
            max_depth=3,
        )

    @pytest.fixture
    def config(self):
        return RunnerConfig(dry_run=True, max_depth=3, max_experiments=5)

    @pytest.mark.asyncio
    async def test_dry_run(self, spec, config):
        runner = AgentRunner(spec, config)
        results = await runner.run()
        assert len(results) >= 1  # at least baseline
        assert results[0].hypothesis == "Baseline evaluation with initial config"

    @pytest.mark.asyncio
    async def test_stop(self, spec, config):
        runner = AgentRunner(spec, config)
        runner.stop()
        # Should not run any experiments after stop
        assert not runner._running

    @pytest.mark.asyncio
    async def test_notebook_populated(self, spec, config):
        runner = AgentRunner(spec, config)
        await runner.run()
        assert len(runner.notebook.entries) > 0

    @pytest.mark.asyncio
    async def test_results_have_caei(self, spec, config):
        runner = AgentRunner(spec, config)
        results = await runner.run()
        for r in results:
            assert r.caei_score >= 0
