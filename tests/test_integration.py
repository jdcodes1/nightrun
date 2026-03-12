"""Integration tests - end-to-end dry-run flow."""
import pytest
from httpx import AsyncClient, ASGITransport
from nightrun.api.app import app
from nightrun.agent.runner import AgentRunner, RunnerConfig
from nightrun.spec.engine import SpecEngine, ExperimentSpec
from nightrun.agent.notebook import LabNotebook
from nightrun.eval.harness import HarnessConfig, HarnessRunner, get_harness
from nightrun.eval.stats import welch_t_test
from nightrun.agent.caei import compute_caei, CAEIInput


class TestEndToEndDryRun:
    """Full dry-run flow: create session → start → get results."""

    @pytest.fixture
    def client(self):
        transport = ASGITransport(app=app)
        return AsyncClient(transport=transport, base_url="http://test")

    @pytest.mark.asyncio
    async def test_full_flow(self, client):
        # 1. Create session
        resp = await client.post("/sessions", json={
            "framework": "trl",
            "base_model": "test-model",
            "dataset_path": "/tmp/test.jsonl",
            "metric_name": "accuracy",
            "seeds": [42, 43],
            "max_depth": 3,
            "dry_run": True,
        })
        assert resp.status_code == 200
        session_id = resp.json()["session_id"]

        # 2. Start session
        resp = await client.post(f"/sessions/{session_id}/start")
        assert resp.status_code == 200
        assert resp.json()["status"] == "running"

        # 3. Wait briefly for background task
        import asyncio
        await asyncio.sleep(2)

        # 4. Get session - should have results
        resp = await client.get(f"/sessions/{session_id}")
        assert resp.status_code == 200
        session = resp.json()
        # Status should be completed or still running
        assert session["status"] in ("running", "completed")

        # 5. Get tree
        resp = await client.get(f"/sessions/{session_id}/tree")
        assert resp.status_code == 200


class TestSpecToEvalPipeline:
    """Test the spec → harness → stats pipeline."""

    @pytest.mark.asyncio
    async def test_pipeline(self):
        engine = SpecEngine()

        # Build spec
        spec = engine.build_spec({
            "framework": "trl",
            "base_model": "test-model",
            "dataset_path": "/tmp/test.jsonl",
            "config": {"learning_rate": 1e-4},
            "seeds": [42, 43, 44],
        })

        # Run harness
        harness_config = HarnessConfig(
            dataset_path=spec.dataset_path,
            metric_name=spec.metric_name,
            seeds=spec.seeds,
        )
        harness = get_harness(harness_config, dry_run=True)
        runner = HarnessRunner(harness)
        result = await runner.run_multi_seed()

        assert result["num_seeds"] == 3
        assert result["mean_value"] is not None

        # Run patched version
        patched = engine.apply_patch(spec, {"learning_rate": 2e-4})
        harness2 = get_harness(HarnessConfig(
            dataset_path=patched.dataset_path,
            metric_name=patched.metric_name,
            seeds=patched.seeds,
        ), dry_run=True)
        runner2 = HarnessRunner(harness2)
        result2 = await runner2.run_multi_seed()

        # Statistical comparison
        values_a = [s["value"] for s in result["per_seed"]]
        values_b = [s["value"] for s in result2["per_seed"]]
        stat = welch_t_test(values_a, values_b)
        assert 0 <= stat.p_value <= 1

        # CAEI scoring
        delta = result2["mean_value"] - result["mean_value"]
        caei = compute_caei(CAEIInput(
            metric_delta=delta,
            p_value=stat.p_value,
            gpu_hours=0.1,
            novelty_score=0.5,
            depth=1,
            parent_metric=result["mean_value"],
        ))
        assert 0 <= caei <= 1


class TestAgentRunnerIntegration:
    """Test the full agent runner in dry-run mode."""

    @pytest.mark.asyncio
    async def test_runner_produces_tree(self):
        spec = ExperimentSpec(
            framework="trl",
            base_model="test-model",
            dataset_path="/tmp/test.jsonl",
            config={"learning_rate": 1e-4},
            seeds=[42, 43],
            max_depth=2,
        )
        config = RunnerConfig(dry_run=True, max_depth=2, max_experiments=4)
        runner = AgentRunner(spec, config)
        results = await runner.run()

        assert len(results) >= 1
        # Baseline should be first
        assert results[0].depth == 0
        # All results should have CAEI scores
        for r in results:
            assert r.caei_score >= 0
        # Notebook should be populated
        assert len(runner.notebook.entries) == len(results)
