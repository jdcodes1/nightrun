"""Extended runner tests."""
import pytest
from nightrun.agent.runner import AgentRunner, RunnerConfig, ExperimentResult
from nightrun.spec.engine import ExperimentSpec


class TestRunnerExtended:
    @pytest.fixture
    def spec(self):
        return ExperimentSpec(
            framework="trl",
            base_model="test-model",
            dataset_path="/tmp/test.jsonl",
            config={"learning_rate": 1e-4},
            metric_name="accuracy",
            seeds=[42, 43],
            max_depth=2,
        )

    @pytest.mark.asyncio
    async def test_infeasibility_stops_loop(self):
        """Test that reaching max_depth stops the loop."""
        spec = ExperimentSpec(
            framework="trl",
            base_model="test",
            dataset_path="/tmp/t",
            config={"learning_rate": 1e-4},
            seeds=[42, 43],
            max_depth=1,  # Very shallow
        )
        config = RunnerConfig(dry_run=True, max_depth=1, max_experiments=20)
        runner = AgentRunner(spec, config)
        results = await runner.run()
        # Should stop after baseline + maybe 1-2 more due to depth limit
        assert len(results) <= 5

    @pytest.mark.asyncio
    async def test_stop_during_run(self, spec):
        config = RunnerConfig(dry_run=True, max_depth=3, max_experiments=100)
        runner = AgentRunner(spec, config)

        import asyncio
        async def stop_after_delay():
            await asyncio.sleep(0.1)
            runner.stop()

        asyncio.create_task(stop_after_delay())
        results = await runner.run()
        # Should have stopped early
        assert len(results) < 100

    @pytest.mark.asyncio
    async def test_experiment_result_fields(self, spec):
        config = RunnerConfig(dry_run=True, max_depth=2, max_experiments=3)
        runner = AgentRunner(spec, config)
        results = await runner.run()
        for r in results:
            assert isinstance(r.node_id, str)
            assert isinstance(r.hypothesis, str)
            assert isinstance(r.config_patch, dict)
            assert r.caei_score >= 0
            assert 0 <= r.p_value <= 1
