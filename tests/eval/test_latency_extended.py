"""Extended latency evaluator tests."""
import pytest
from nightrun.eval.latency import LatencyEvaluator, LatencyConfig


class TestLatencyBenchmark:
    def test_benchmark_with_stub(self):
        evaluator = LatencyEvaluator(LatencyConfig(benchmark_latency_ms=1000))
        result = evaluator.stage3_benchmark(num_samples=50)
        assert result.stage == 3
        assert result.metric_value > 0
        assert "P50" in result.details

    def test_benchmark_with_real_fn(self):
        def fast_fn():
            return sum(range(100))
        evaluator = LatencyEvaluator(LatencyConfig(benchmark_latency_ms=1000))
        result = evaluator.stage3_benchmark(inference_fn=fast_fn, num_samples=10)
        assert result.passed
        assert result.metric_value < 1000

    def test_pipeline_stops_at_stage2(self):
        evaluator = LatencyEvaluator(LatencyConfig(
            quality_threshold=0.5,
            estimated_latency_ms=0.001,  # very strict
        ))
        results = evaluator.run_pipeline(quality_score=0.8, model_params_m=100)
        assert len(results) == 2
        assert not results[1].passed

    def test_pipeline_all_pass(self):
        evaluator = LatencyEvaluator(LatencyConfig(
            quality_threshold=0.5,
            estimated_latency_ms=10000,
            benchmark_latency_ms=10000,
        ))
        results = evaluator.run_pipeline(quality_score=0.8, model_params_m=100)
        assert len(results) == 3
        assert all(r.passed for r in results)
